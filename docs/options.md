# オプション

## コマンドのオプション

`say` と `worker` に共通のオプションです。

| オプション | 意味 |
|---|---|
| `--threads N` | 計算に使うスレッドの数。既定は物理コアの数で、cgroup の CPU の割り当て(`cpu.max`)があれば、それを切り上げた数まで。macOS では性能コアの数。制限が外から見えない環境では、少なくすると速くなる |
| `--precision P[,部分=P]...` | DiT と codec の行列の積を計算する精度(`f32`、`bf16`、`int8`)。既定は `int8`。部分ごとに別の精度も選べる(下の「精度」を参照) |
| `--low-memory` | 必要な重みを段階ごとに読み込み、使い終わったら手放す。メモリーは大きく減るが、遅くなる(下の「メモリーを減らす」を参照) |
| `--parallel N` | `worker` と `serve` で、N 個のリクエストを同時に合成する。スレッドは N 組に等しく分ける。既定は1。重みは共有するので、増えるメモリーは1組あたり200 MiB ほど。コアの多い機械で全体の速さを上げるためのもので、1つのリクエストにかかる時間は延びる |
| `--add-voice NAME=FILE` | `worker` で使う声を voice file から登録する。何度でも指定できる |
| `--voice FILE\|none` | `say` で使う声。`none` は声をモデルに任せる |
| `--text TEXT`、`-o OUT.wav` | `say` が読むテキストと、書き出す WAVE ファイル |
| `--original-audio FILE`、`--original-text TEXT` | `say` で、前の音声の WAVE ファイルと、その音声で話している言葉。両方を渡すと、`--text` をその続きとして読む |

MODEL には `.gguf` のファイルのパスか、`irodori-tts-v5-mf`、`irodori-tts-v5`、`irodori-tts-v5-pdd4`、`irodori-tts-v5-pdd2` の名前を渡します。名前には `:q8_0`(既定)か `:f16` を付けられます。名前で渡したモデルがまだなければ、最初に取ってきます。

`voice` のオプションは次のとおりです。

| オプション | 意味 |
|---|---|
| `--lufs X` | 参照音声の音量を X LUFS にそろえる。既定はモデルの値(-16) |
| `--keep-loudness` | 音量をそろえず、録音のまま使う。ピークが1を超える場合だけ下げる |
| `--model MODEL` | codec を読むモデル。既定は `irodori-tts-v5-mf`。どのモデルも同じ codec の encoder を使うので、どれで作った voice file もすべてのモデルで使える |

参照音声は WAVE(16、24、32ビットの整数か32ビットの浮動小数点)で、サンプリングレートとチャンネル数は問いません。1本は120秒まで、複数を渡すとつないで1つの声にし、合計も120秒までです。

## リクエストのオプション

`irodori-cpu options MODEL` を実行すると、そのモデルが受け付けるオプションの名前、型、範囲、既定値と、コマンドのオプションを表示します。`--json` を付けると、同じ内容を JSON で書きます。`worker` ではリクエストの JSON の項目として、`say` と `worker` のコマンドラインでは `--steps 8` のようにハイフンでつないだ名前で渡します。コマンドラインの値は、すべてのリクエストの既定値になります。各項目の意味と既定値は speech.cpp の [Irodori-TTS のページ](https://github.com/nyosegawa/speech.cpp/blob/main/docs/models/irodori-tts.md)にあります。既定値はモデルのファイルに書かれた公式の値を使います。

すべてのモデルが受け付けるもの:

| 名前 | 意味 |
|---|---|
| `voice` | `none` か、登録した声の名前 |
| `seed` | 乱数の種。指定しなければ毎回変わり、`end` の行で使った値を返す |
| `steps` | サンプリングのステップ数。PDD の2つは、それぞれ4ステップと2ステップで動くように作られているので、受け付けない |
| `speed`、`seconds`、`duration_scale` | 話す速さ、長さの指定、予測した長さの倍率 |
| `instructions` | 話し方の指示(例: 「明るく元気な話し方」) |
| `keep_tail`、`tail_window_size`、`tail_std_threshold`、`tail_mean_threshold` | 音声の末尾の無音を切る処理 |
| `language` | `auto` か `ja` |
| `original_text` | 前の音声で話している言葉。前の音声(worker の `chunk`、serve の `original_audio`、`say` の `--original-audio`)と一緒に渡すと、その続きを話す。すべてのリクエストに共通の既定値にはできない |

`speed` を上げると、モデルに渡す音声の長さが短くなります。モデルはその長さに収まるように速く話しますが、速さには限りがあり、間に合わないときは文末の言葉を落とします。このときエラーは出ません。声を指定しない v5-Small と v5-Small-MF で試したところ、1.4までは最後まで話し、1.6では文末を落としました。声によっては1.4でも落とします。文を短く分けても変わりません。1.2より速くするときは、できた音声を一度聞いて確かめてください。

v5-Small と PDD の2つが受け付けるもの:

| 名前 | 意味 |
|---|---|
| `voice_caption` | `voice` が `none` のときに、声を言葉で指定する(例: 「落ち着いた低い声の中年男性」) |

### 音声を作る decoder を選ぶ

`codec_decoder` は、モデルが作った潜在表現を音声に戻す方法を選びます。省くと、これまでと同じ `original` を使います。選べる decoder が1つだけのときは、この項目を省いてください。

| 値 | 使えるモデルと音声の違い |
|---|---|
| `original` | どのモデルにも入っている 48 kHz の decoder です。 |
| `w768-48k`、`w384-48k` | PDD の2つに入っている DeNA の軽量版です。どちらも 48 kHz で、`w384-48k` は速いぶん少し自然さが落ちます。 |
| `fast-24k` | どのモデルでも使えます。Aratako の Fast Decoder が 24 kHz の音声を作ります。12 kHz より高い音は入りません。 |

```sh
irodori-cpu say irodori-tts-v5-mf --codec-decoder fast-24k --voice none --text "明日は晴れるそうです。" -o fast.wav
```

`--codec-decoder fast-24k` を付けると、初回に公式の重みから約 37 MB を取得して、モデルと同じ保存先に GGUF として置きます。Python は要りません。低い精度にすると音質が落ちるため、`--precision` の指定にかかわらず、この decoder は公式実装と同じ `f32` で計算します。

モデルのオプションを調べるとき、`irodori-cpu options MODEL --json` は、追加で取得できる decoder の名前を `downloadable_codec_decoders` に返します。取得後は、その名前が `codec_decoder` の `choices` に移ります。オプションを調べるだけでは decoder を取得しません。

`worker` や `serve` でリクエストごとに切り替えるときは、起動前に `irodori-cpu pull fast-24k` を実行してください。起動後は `"codec_decoder":"fast-24k"` を送ったときだけ使います。起動時に `--codec-decoder fast-24k` を付けた場合は、こちらが既定になります。

`say` は 24 kHz の WAVE を書きます。`serve` で 24 kHz の PCM を指定したときも、そのまま返します。`worker` と `serve` の 48 kHz 出力では、サンプリングレートを 48 kHz に変換します。音量が大きいところでは、公式実装と同じく、16ビットで表せる範囲を超えた波形の先端が切れることがあります。

### ガイダンス

v5-Small だけが受け付けるもの:

| 名前 | 意味 |
|---|---|
| `cfg_scale_text`、`cfg_scale_speaker`、`cfg_scale_instructions`、`cfg_scale_voice_caption`、`cfg_scale_tag` | guidance の強さ。0にするとその条件の guidance を止める |
| `cfg_guidance_mode` | `independent` か `alternating` |
| `cfg_min_t`、`cfg_max_t`、`cfg_min_t_instructions`、`cfg_min_t_voice_caption`、`cfg_min_t_tag` | guidance をかける時刻の範囲 |
| `truncation_factor`、`rescale_k`、`rescale_sigma`、`sway_coeff` | ノイズの切り詰め、速度の補正、ステップの配置 |
| `speaker_uncond_mode`、`speaker_kv_scale`、`speaker_kv_min_t`、`speaker_kv_max_layers` | 話者の条件の扱い |

受け付けないオプションを渡すと、`unsupported` のエラーになります。型が違えば `invalid_argument`、範囲の外なら `out_of_range` です。

## 精度

`--precision` は起動時に1つ選びます。重みは起動時に、選んだ精度で計算しやすい形に並べ直して持ちます。テキストと caption のエンコーダ、話者のエンコーダ、長さの予測は、時間の数%しか使わないうえに精度を下げると公式との差が大きくなるので、どの精度でも `f32` で計算します。

| 精度 | 計算 | x86 で必要な命令 | 向いている用途 |
|---|---|---|---|
| `f32` | ファイルの重みのまま(F16 は半精度のまま)、積を float32 で足す | AVX-512F/BW/VL か、AVX2・FMA・F16C | 公式の実装にいちばん近い音声がほしいとき |
| `bf16` | 重みと入力を BF16 に丸め、積を float32 で足す | AVX-512F/BW/VL か、AVX2・FMA・F16C。AVX512_BF16 か AMX があれば使う。AVX2 では float32 に広げて計算するので、`f32` より速くならない | 速さと品質の両方がほしいとき |
| `int8` | 重みは出力チャンネルごと、入力はフレームごとに1つのスケールで8ビットにし、積を整数で足す | AVX-512F/BW/VL か、AVX2・FMA・F16C。AVX512_VNNI か AMX があれば使い、数倍速くなる。AVX-VNNI があれば使う | いちばん速く、メモリも少なくしたいとき |

ARM の CPU では、どの精度も Advanced SIMD で動きます。`int8` は dotprod か i8mm があると数倍速くなり、Apple M4 以降では行列の積を SME2 で計算します。SME2 のない Apple の CPU では、`bf16` は `f32` とほとんど同じ速さです。

最初の値のあとに `部分=精度` をコンマで続けると、その部分だけを別の精度で計算します。書かなかった部分のうち、`dit` と `codec` は最初の値に従い、`attention` は `f32` のままです。

| 部分 | 選べる精度 | 計算するもの |
|---|---|---|
| `dit` | `f32`、`bf16`、`int8` | DiT の行列の積 |
| `codec` | `f32`、`bf16`、`int8` | codec の行列の積 |
| `attention` | `f32`、`bf16` | DiT の attention。`bf16` では q、k、v と softmax の重みを BF16 に丸めて計算します |

```
--precision int8,attention=bf16   積を int8 で、DiT の attention を BF16 で計算する
--precision f32,codec=int8        DiT は f32 のまま、codec だけ int8 で計算する
```

`attention=bf16` にすると、開発に使った VM の `int8` では2〜3%速くなりました。Muse の VM では、差が測れるほどではありませんでした。DiT を `f32` のままにすると、公式の実装と同じテイクのまま、codec だけを速くできます。

`bf16` と `int8` の音声は、`f32` と波形が一致しません。積の丸めがサンプリングの道筋を変えるので、同じ文を別のテイクで読んだような音声になります。音声認識で聞き取らせた CER は、どの精度でもほぼ同じでした([accuracy.md](accuracy.md))。

codec の残差ユニットにある幅7の畳み込みは、384チャンネルまでなら、どの精度でも離散フーリエ変換を通して計算します。重みの変換は起動時に float32 で1度だけ計算し、選んだ精度の形で持ちます。掛け算の回数はおよそ3分の1になります。公式の音声との差は、`f32` ではわずかに縮み、`bf16` と `int8` ではわずかに広がります。

Q8_0 のファイルはどの精度でも読めます。DiT と codec の重みは、`int8` では出力チャンネルごとのスケールで8ビットに丸め直し、`f32` では半精度に直して計算します。テキストのエンコーダなど `f32` で計算する部分は、Q8_0 のまま持ち、計算のときに値を戻します。

## メモリーを減らす

ふだんは、起動時にすべての重みを計算しやすい形に並べ直して持ち続けます。そのため、2つ目からの文はすぐに作り始められます。

`--low-memory` を付けると、テキストのエンコーダを1層ずつ読み込み、長さの予測、DiT、codec もそれぞれの段階で読み込んで、使い終わったら手放します。文を作っていないあいだのメモリーは数十 MiB になり、作っているあいだも半分以下に減ります。その代わり、文ごとに重みを並べ直すので遅くなります。音声は、付けないときとサンプル単位で同じです。重みはモデルのファイルから読み直すので、ファイルがメモリーのキャッシュに残らない環境では、ディスクを読む時間も加わります。
