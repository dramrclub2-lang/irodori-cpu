#include "audio/aac.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "audio/aac-huffman.h"
#include "audio/aac-psycho.h"
#include "audio/aac-quant.h"
#include "audio/aac-tables.h"
#include "audio/aac-tns.h"
#include "audio/bitwriter.h"
#include "audio/fft.h"

namespace irodori::audio {

using namespace aac;

struct AacEncoder::Impl {
    const RateConfig * cfg_ = nullptr;
    int bitrate_kbps_ = kDefaultBitrateKbps;
    double mean_frame_bits_ = 0.0;
    double max_reservoir_ = 0.0;
    double reservoir_ = 0.0;
    float avg_pe_ = 1200.0f;

    Mdct mdct_long_{2048};
    Mdct mdct_short_{256};
    PsychoModel psycho_;

    // Input buffer and 3-frame PCM history: [frame t-2, frame t-1, frame t] for 1-frame lookahead.
    float in_buf_[kFrameSamples]{};
    int in_fill_ = 0;
    float pcm_hist_[3 * kFrameSamples]{};
    bool has_samples_ = false;
    bool finished_ = false;

    bool has_queued_ = false;
    PsychoResult queued_psy_;
    int prev_seq_ = kOnlyLong;
    int prev_shape_ = kShapeKbd;

    Impl(int sample_rate, int bitrate_kbps)
        : cfg_(rate_config(sample_rate)),
          bitrate_kbps_(bitrate_kbps),
          psycho_(cfg_ ? *cfg_ : *rate_config(48000)) {
        if (!cfg_) {
            throw std::invalid_argument("AAC encoder supports 16000, 22050, 24000, 32000, 44100, or 48000 Hz (got " +
                                        std::to_string(sample_rate) + ")");
        }
        if (bitrate_kbps < 16 || bitrate_kbps > 256) {
            throw std::invalid_argument("AAC encoder mono bitrate must be between 16 and 256 kbps (got " +
                                        std::to_string(bitrate_kbps) + ")");
        }
        mean_frame_bits_ = static_cast<double>(bitrate_kbps_) * 1000.0 * kFrameSamples / cfg_->sample_rate;
        // ISO/IEC 13818-7 Section 8.2.2: single-channel bit reservoir <= 6144 bits.
        max_reservoir_ = std::clamp(6144.0 - mean_frame_bits_, 0.0, 4096.0);
        reservoir_ = max_reservoir_ * 0.5;
    }

    int next_window_sequence(bool cur_attack, bool next_attack) const {
        if (prev_seq_ == kLongStart) return kEightShort;
        if (prev_seq_ == kEightShort) {
            return (cur_attack || next_attack) ? kEightShort : kLongStop;
        }
        return next_attack ? kLongStart : kOnlyLong;
    }

    int frame_target_bits(const PsychoResult & psy, int seq) {
        avg_pe_ = 0.9f * avg_pe_ + 0.1f * psy.pe;
        double target = mean_frame_bits_;
        const double pe_delta = static_cast<double>(psy.pe - avg_pe_) * 0.45;
        target += std::clamp(pe_delta, -0.35 * mean_frame_bits_, 0.60 * mean_frame_bits_);
        if (seq == kEightShort) target *= 1.35;

        const double desired = max_reservoir_ * 0.5;
        if (reservoir_ > desired) {
            target += 0.25 * (reservoir_ - desired);
        } else if (reservoir_ < desired * 0.5) {
            target -= 0.20 * (desired * 0.5 - reservoir_);
        }

        const double avail = std::min(6144.0, reservoir_ + mean_frame_bits_);
        // Subtract 56 bits for the 7-byte ADTS header.
        const int max_payload = std::max(128, static_cast<int>(std::floor(avail)) - 56);
        return std::clamp(static_cast<int>(std::lround(target)) - 56, 128, max_payload);
    }

    void emit_adts_frame(const FrameData & frame, std::string & out) {
        const bool is_short = (frame.window_sequence == kEightShort);
        const int * swb = is_short ? cfg_->swb_short : cfg_->swb_long;

        BitWriter payload(static_cast<size_t>((frame.payload_bits + 7) / 8 + 16));
        payload.put(0u, 3);  // ID_SCE
        payload.put(0u, 4);  // element_instance_tag
        payload.put(static_cast<uint32_t>(frame.global_gain), 8);

        // ics_info()
        payload.put(0u, 1);  // ics_reserved_bit
        payload.put(static_cast<uint32_t>(frame.window_sequence), 2);
        payload.put(static_cast<uint32_t>(frame.window_shape), 1);
        if (is_short) {
            payload.put(static_cast<uint32_t>(frame.max_sfb), 4);
            payload.put(static_cast<uint32_t>(frame.scale_factor_grouping), 7);
        } else {
            payload.put(static_cast<uint32_t>(frame.max_sfb), 6);
            payload.put(0u, 1);  // predictor_data_present = 0
        }

        write_section_data(payload, frame.sections, is_short);
        write_scalefactor_data(payload, frame.sections, frame.global_gain, frame.sf);
        payload.put(0u, 1);  // pulse_data_present = 0
        payload.put(frame.tns.present ? 1u : 0u, 1);
        if (frame.tns.present) write_tns_data(payload, frame.tns, is_short);
        payload.put(0u, 1);  // gain_control_data_present = 0
        write_spectral_data(payload, frame.sections, frame.q_grouped, frame.group_len, swb);

        payload.put(7u, 3);  // ID_END
        payload.align_byte();

        const size_t frame_len = 7 + payload.bytes().size();
        BitWriter adts(7);
        adts.put(0xFFFu, 12);                              // syncword
        adts.put(0u, 1);                                   // ID = MPEG-4
        adts.put(0u, 2);                                   // layer = 0
        adts.put(1u, 1);                                   // protection_absent = 1 (no CRC)
        adts.put(1u, 2);                                   // profile = AAC-LC (2 - 1)
        adts.put(static_cast<uint32_t>(cfg_->fs_index), 4);
        adts.put(0u, 1);                                   // private_bit
        adts.put(1u, 3);                                   // channel_configuration = mono
        adts.put(0u, 1);                                   // original_copy
        adts.put(0u, 1);                                   // home
        adts.put(0u, 1);                                   // copyright_id_bit
        adts.put(0u, 1);                                   // copyright_id_start
        adts.put(static_cast<uint32_t>(frame_len), 13);    // aac_frame_length
        adts.put(0x7FFu, 11);                              // adts_buffer_fullness = VBR
        adts.put(0u, 2);                                   // number_of_raw_data_blocks_in_frame = 0
        adts.align_byte();

        out.append(reinterpret_cast<const char *>(adts.bytes().data()), 7);
        out.append(reinterpret_cast<const char *>(payload.bytes().data()), payload.bytes().size());

        const double actual_bits = static_cast<double>(frame_len * 8);
        reservoir_ = std::clamp(reservoir_ + mean_frame_bits_ - actual_bits, 0.0, max_reservoir_);
    }

    void push_frame(const float * pcm1024, std::string & out) {
        // Shift history so [0..2047] is the previous frame's 2048-sample MDCT window
        // and [1024..3071] is the new (lookahead) frame's 2048-sample MDCT window.
        std::memmove(pcm_hist_, pcm_hist_ + kFrameSamples, 2 * kFrameSamples * sizeof(float));
        std::memcpy(pcm_hist_ + 2 * kFrameSamples, pcm1024, kFrameSamples * sizeof(float));

        const PsychoResult next_psy = psycho_.analyze(pcm_hist_ + kFrameSamples);

        if (!has_queued_) {
            queued_psy_ = next_psy;
            has_queued_ = true;
            return;
        }

        const int seq = next_window_sequence(queued_psy_.attack, next_psy.attack);
        const int cur_shape = (seq == kOnlyLong) ? kShapeKbd : kShapeSine;
        const int max_payload = std::max(128, static_cast<int>(std::floor(std::min(6144.0, reservoir_ + mean_frame_bits_))) - 56);
        const int target_payload = frame_target_bits(queued_psy_, seq);

        FrameData frame;
        encode_aac_frame(pcm_hist_, queued_psy_, seq, prev_shape_, cur_shape, *cfg_, bitrate_kbps_,
                         target_payload, max_payload, mdct_long_, mdct_short_, frame);
        emit_adts_frame(frame, out);

        prev_seq_ = seq;
        prev_shape_ = cur_shape;
        queued_psy_ = next_psy;
    }

    void write(const float * samples, size_t n, std::string & out) {
        if (finished_) throw std::logic_error("AacEncoder::write called after finish()");
        if (n == 0) return;
        has_samples_ = true;

        size_t pos = 0;
        while (pos < n) {
            const size_t take = std::min(n - pos, static_cast<size_t>(kFrameSamples - in_fill_));
            for (size_t i = 0; i < take; i++) {
                const float s = samples[pos + i];
                in_buf_[in_fill_ + static_cast<int>(i)] = std::isfinite(s) ? std::clamp(s, -1.0f, 1.0f) : 0.0f;
            }
            in_fill_ += static_cast<int>(take);
            pos += take;
            if (in_fill_ == kFrameSamples) {
                push_frame(in_buf_, out);
                in_fill_ = 0;
            }
        }
    }

    void finish(std::string & out) {
        if (finished_) return;
        finished_ = true;
        if (!has_samples_) return;

        if (in_fill_ > 0) {
            std::fill(in_buf_ + in_fill_, in_buf_ + kFrameSamples, 0.0f);
            push_frame(in_buf_, out);
            in_fill_ = 0;
        }
        // Flush lookahead frame (1) + MDCT right-half overlap (1), and close any open short sequence cleanly.
        const float zeros[kFrameSamples]{};
        push_frame(zeros, out);
        push_frame(zeros, out);
        while (prev_seq_ == kLongStart || prev_seq_ == kEightShort) push_frame(zeros, out);
    }
};

AacEncoder::AacEncoder(int sample_rate, int bitrate_kbps)
    : impl_(std::make_unique<Impl>(sample_rate, bitrate_kbps)) {}

AacEncoder::~AacEncoder() = default;
AacEncoder::AacEncoder(AacEncoder &&) noexcept = default;
AacEncoder & AacEncoder::operator=(AacEncoder &&) noexcept = default;

void AacEncoder::write(const float * samples, size_t n, std::string & out) { impl_->write(samples, n, out); }
void AacEncoder::finish(std::string & out) { impl_->finish(out); }

}  // namespace irodori::audio
