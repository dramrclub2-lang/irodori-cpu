#include "audio/mp3.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string>
#include <vector>

#include "audio/bitwriter.h"
#include "audio/mp3-filterbank.h"
#include "audio/mp3-huffman.h"
#include "audio/mp3-psycho.h"
#include "audio/mp3-quant.h"
#include "audio/mp3-tables.h"

namespace irodori::audio {

using namespace mp3;

struct Mp3Encoder::Impl {
    struct PendingGranule {
        float xr[kSamplesPerGranule]{};
        int block_type = kBlockNormal;
    };

    struct PendingFrame {
        uint8_t header_side[21]{};
        size_t slot_start = 0;
        size_t slot_len = 0;
    };

    int sample_rate_ = 48000;
    int sr_index_ = 1;
    int bitrate_kbps_ = kDefaultBitrateKbps;
    int br_index_ = 9;
    int base_frame_bytes_ = 0;
    int pad_rem_ = 0;
    int pad_num_ = 0;
    int max_resv_bytes_ = 0;

    Filterbank filterbank_;
    AttackDetector attacks_;

    float in_buf_[kSamplesPerGranule]{};
    int in_fill_ = 0;
    bool has_samples_ = false;
    bool finished_ = false;

    // 1-granule lookahead for window-switching state machine.
    bool has_queued_ = false;
    float queued_pcm_[kSamplesPerGranule + AttackDetector::kOffset]{};
    bool queued_attack_ = false;
    int prev_block_type_ = kBlockNormal;

    // Frame accumulator (2 granules per MPEG-1 frame).
    PendingGranule frame_gr_[2];
    int frame_gr_count_ = 0;

    // Bit reservoir frame emitter.
    std::deque<PendingFrame> pending_frames_;
    std::vector<uint8_t> main_stream_;
    size_t stream_base_ = 0;
    size_t total_slots_ = 0;

    Impl(int sample_rate, int bitrate_kbps)
        : sample_rate_(sample_rate),
          sr_index_(sample_rate_index(sample_rate)),
          bitrate_kbps_(bitrate_kbps),
          br_index_(bitrate_index(bitrate_kbps)) {
        if (sr_index_ < 0) {
            throw std::invalid_argument("MP3 encoder supports MPEG-1 sample rates 32000, 44100, or 48000 Hz (got " +
                                        std::to_string(sample_rate) + ")");
        }
        if (br_index_ < 0) {
            throw std::invalid_argument("MP3 encoder unsupported MPEG-1 Layer III bitrate: " +
                                        std::to_string(bitrate_kbps) + " kbps");
        }
        const int num = 144000 * bitrate_kbps_;
        base_frame_bytes_ = num / sample_rate_;
        pad_num_ = num % sample_rate_;

        // ISO/IEC 11172-3: 320 kbps uses main_data_begin = 0; lower rates cap reservoir at min(511 bytes, 7680 - frame_bits).
        if (br_index_ == 14) {
            max_resv_bytes_ = 0;
        } else {
            const int max_by_buf = std::max(0, (7680 - base_frame_bytes_ * 8) / 8);
            max_resv_bytes_ = std::min(511, max_by_buf);
        }
    }

    int next_block_type(bool cur_attack, bool next_attack) const {
        if (prev_block_type_ == kBlockStart) return kBlockShort;
        if (prev_block_type_ == kBlockShort) {
            return (cur_attack || next_attack) ? kBlockShort : kBlockStop;
        }
        return next_attack ? kBlockStart : kBlockNormal;
    }

    void push_granule(const float * pcm576, std::string & out) {
        std::memcpy(queued_pcm_ + kSamplesPerGranule, pcm576, AttackDetector::kOffset * sizeof(float));
        const bool attack = attacks_.analyze(queued_pcm_);
        if (!has_queued_) {
            std::memcpy(queued_pcm_, pcm576, kSamplesPerGranule * sizeof(float));
            queued_attack_ = attack;
            has_queued_ = true;
            return;
        }

        const int bt = next_block_type(queued_attack_, attack);
        PendingGranule & pg = frame_gr_[frame_gr_count_++];
        pg.block_type = bt;
        filterbank_.analyze(queued_pcm_, bt, sr_index_, pg.xr);

        prev_block_type_ = bt;
        std::memcpy(queued_pcm_, pcm576, kSamplesPerGranule * sizeof(float));
        queued_attack_ = attack;

        if (frame_gr_count_ == 2) {
            encode_frame(out);
            frame_gr_count_ = 0;
        }
    }

    int granule_target_bits(int block_type, int mean_bits, int resv_bits) const {
        const int capacity = max_resv_bytes_ * 8;
        const float adjustment = 0.14f * (resv_bits - 0.675f * capacity);
        float target = mean_bits + std::clamp(adjustment, -0.18f * mean_bits, 0.55f * mean_bits);

        // Save most of a full reservoir for the attack itself. Spending it
        // on the start window leaves audible pre-echo after a pause.
        const int surplus = std::max(0, resv_bits - 3 * capacity / 4);
        if (block_type == kBlockShort) target += 0.25f * mean_bits + 2 * surplus;
        else if (block_type != kBlockNormal) target += 0.25f * surplus;
        return static_cast<int>(target);
    }

    void encode_frame(std::string & out) {
        int padding = 0;
        if (pad_num_ > 0) {
            pad_rem_ += pad_num_;
            if (pad_rem_ >= sample_rate_) {
                padding = 1;
                pad_rem_ -= sample_rate_;
            }
        }
        const int frame_bytes = base_frame_bytes_ + padding;
        const int slot_len = frame_bytes - 21;

        size_t cursor = stream_base_ + main_stream_.size();
        size_t resv_bytes = total_slots_ - cursor;
        if (static_cast<int>(resv_bytes) > max_resv_bytes_) {
            const size_t pad = resv_bytes - static_cast<size_t>(max_resv_bytes_);
            main_stream_.insert(main_stream_.end(), pad, 0u);
            cursor += pad;
            resv_bytes = static_cast<size_t>(max_resv_bytes_);
        }

        const int main_data_begin = static_cast<int>(resv_bytes);
        const int total_avail_bits = (main_data_begin + slot_len) * 8;
        const int mean_gr_bits = (slot_len * 8) / 2;

        GranuleData gr[2];
        int available = total_avail_bits;
        for (int g = 0; g < 2; ++g) {
            const auto & pg = frame_gr_[g];
            const int reserve = std::max(0, available - (2 - g) * mean_gr_bits);
            const int limit = available - (g == 0 ? std::min(mean_gr_bits / 2, 160) : 0);
            const int target = granule_target_bits(pg.block_type, mean_gr_bits, reserve);
            quantize_granule(pg.xr, pg.block_type, sr_index_, bitrate_kbps_, std::min(target, limit), gr[g]);
            available -= gr[g].part2_3_length;
        }

        int scfsi[4] = {0, 0, 0, 0};
        optimize_scfsi(gr[0], gr[1], scfsi);

        // Assemble 4-byte MPEG-1 header + 17-byte mono side information.
        BitWriter hdr(21);
        hdr.put(0x7FFu, 11);
        hdr.put(3u, 2);  // MPEG-1
        hdr.put(1u, 2);  // Layer III
        hdr.put(1u, 1);  // No CRC
        hdr.put(static_cast<uint32_t>(br_index_), 4);
        hdr.put(static_cast<uint32_t>(sr_index_), 2);
        hdr.put(static_cast<uint32_t>(padding), 1);
        hdr.put(0u, 1);  // Private
        hdr.put(3u, 2);  // Single channel (mono)
        hdr.put(0u, 2);  // Mode extension
        hdr.put(0u, 1);  // Copyright
        hdr.put(1u, 1);  // Original
        hdr.put(0u, 2);  // Emphasis

        hdr.put(static_cast<uint32_t>(main_data_begin), 9);
        hdr.put(0u, 5);  // Private bits (mono)
        for (int b = 0; b < 4; b++) hdr.put(static_cast<uint32_t>(scfsi[b]), 1);
        for (int g = 0; g < 2; g++) {
            hdr.put(static_cast<uint32_t>(gr[g].part2_3_length), 12);
            hdr.put(static_cast<uint32_t>(gr[g].huff.big_values), 9);
            hdr.put(static_cast<uint32_t>(gr[g].global_gain), 8);
            hdr.put(static_cast<uint32_t>(gr[g].scalefac_compress), 4);
            if (gr[g].block_type != kBlockNormal) {
                hdr.put(1u, 1);
                hdr.put(static_cast<uint32_t>(gr[g].block_type), 2);
                hdr.put(0u, 1);  // mixed_block_flag = 0
                hdr.put(static_cast<uint32_t>(gr[g].huff.table_select[0]), 5);
                hdr.put(static_cast<uint32_t>(gr[g].huff.table_select[1]), 5);
                for (int w = 0; w < 3; w++) hdr.put(static_cast<uint32_t>(gr[g].subblock_gain[w]), 3);
            } else {
                hdr.put(0u, 1);
                hdr.put(static_cast<uint32_t>(gr[g].huff.table_select[0]), 5);
                hdr.put(static_cast<uint32_t>(gr[g].huff.table_select[1]), 5);
                hdr.put(static_cast<uint32_t>(gr[g].huff.table_select[2]), 5);
                hdr.put(static_cast<uint32_t>(gr[g].huff.region0_count), 4);
                hdr.put(static_cast<uint32_t>(gr[g].huff.region1_count), 3);
            }
            hdr.put(static_cast<uint32_t>(gr[g].preflag), 1);
            hdr.put(static_cast<uint32_t>(gr[g].scalefac_scale), 1);
            hdr.put(static_cast<uint32_t>(gr[g].huff.count1_table), 1);
        }
        hdr.align_byte();

        // Assemble main_data bits for both granules and byte-align with zero ancillary bits.
        BitWriter data_bw(static_cast<size_t>((gr[0].part2_3_length + gr[1].part2_3_length + 7) / 8));
        for (int g = 0; g < 2; g++) {
            write_scalefactors(data_bw, gr[g], g, scfsi);
            write_huffman(data_bw, gr[g].ix, gr[g].huff, gr[g].block_type, sr_index_);
        }
        data_bw.align_byte();
        main_stream_.insert(main_stream_.end(), data_bw.bytes().begin(), data_bw.bytes().end());

        PendingFrame pf;
        std::memcpy(pf.header_side, hdr.bytes().data(), 21);
        pf.slot_start = total_slots_;
        pf.slot_len = static_cast<size_t>(slot_len);
        pending_frames_.push_back(pf);
        total_slots_ += pf.slot_len;

        drain_ready_frames(out);
    }

    void drain_ready_frames(std::string & out) {
        const size_t written_end = stream_base_ + main_stream_.size();
        while (!pending_frames_.empty()) {
            const PendingFrame & f = pending_frames_.front();
            if (written_end < f.slot_start + f.slot_len) break;
            out.append(reinterpret_cast<const char *>(f.header_side), 21);
            const size_t rel = f.slot_start - stream_base_;
            out.append(reinterpret_cast<const char *>(main_stream_.data() + rel), f.slot_len);
            pending_frames_.pop_front();
        }
        // Compact consumed bytes from the front of main_stream_.
        const size_t keep_from = pending_frames_.empty() ? written_end : pending_frames_.front().slot_start;
        if (keep_from > stream_base_ + 4096) {
            const size_t drop = keep_from - stream_base_;
            main_stream_.erase(main_stream_.begin(), main_stream_.begin() + static_cast<ptrdiff_t>(drop));
            stream_base_ = keep_from;
        }
    }

    void write(const float * samples, size_t n, std::string & out) {
        if (finished_) throw std::logic_error("Mp3Encoder::write called after finish()");
        if (n == 0) return;
        has_samples_ = true;

        size_t pos = 0;
        while (pos < n) {
            const size_t take = std::min(n - pos, static_cast<size_t>(kSamplesPerGranule - in_fill_));
            for (size_t i = 0; i < take; i++) {
                const float s = samples[pos + i];
                in_buf_[in_fill_ + static_cast<int>(i)] = std::isfinite(s) ? std::clamp(s, -1.0f, 1.0f) : 0.0f;
            }
            in_fill_ += static_cast<int>(take);
            pos += take;
            if (in_fill_ == kSamplesPerGranule) {
                push_granule(in_buf_, out);
                in_fill_ = 0;
            }
        }
    }

    void finish(std::string & out) {
        if (finished_) return;
        finished_ = true;
        if (!has_samples_) return;

        if (in_fill_ > 0) {
            std::fill(in_buf_ + in_fill_, in_buf_ + kSamplesPerGranule, 0.0f);
            push_granule(in_buf_, out);
            in_fill_ = 0;
        }

        // Flush lookahead granule (1) + MDCT/PQMF filterbank tail (2), plus 1 if needed to close the final frame.
        const float zeros[kSamplesPerGranule]{};
        for (int i = 0; i < 3; i++) push_granule(zeros, out);
        if (frame_gr_count_ != 0) push_granule(zeros, out);

        // Pad remaining reservoir space with zero ancillary bytes and emit all queued frames.
        const size_t written_end = stream_base_ + main_stream_.size();
        if (written_end < total_slots_) {
            main_stream_.insert(main_stream_.end(), total_slots_ - written_end, 0u);
        }
        drain_ready_frames(out);
    }
};

Mp3Encoder::Mp3Encoder(int sample_rate, int bitrate_kbps)
    : impl_(std::make_unique<Impl>(sample_rate, bitrate_kbps)) {}

Mp3Encoder::~Mp3Encoder() = default;
Mp3Encoder::Mp3Encoder(Mp3Encoder &&) noexcept = default;
Mp3Encoder & Mp3Encoder::operator=(Mp3Encoder &&) noexcept = default;

void Mp3Encoder::write(const float * samples, size_t n, std::string & out) { impl_->write(samples, n, out); }
void Mp3Encoder::finish(std::string & out) { impl_->finish(out); }

}  // namespace irodori::audio
