# OpenAI の音声合成 API を使う

`irodori-cpu serve` はモデルを読み込んで、HTTP で音声合成のリクエストを待ちます。OpenAI のクライアントを使うときは、接続先の URL を `http://127.0.0.1:8080/v1` にします。

## まず1文を読む

```sh
irodori-cpu serve irodori-tts-v5-mf
```

起動したら、別のターミナルから文章を送ります。次の例では、声をモデルに任せて、音声を `hello.mp3` に保存します。

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"こんにちは。","voice":"none"}' \
  -o hello.mp3
```

サーバーを止めるには、起動したターミナルで Ctrl+C を押します。

## 声を登録して何文か読む

録音から `voice` コマンドで voice file を作り、起動時に `--add-voice` で名前を付けます。何度でも指定できます。

```sh
irodori-cpu voice ref.wav me.voice.gguf
irodori-cpu serve irodori-tts-v5-mf --add-voice me=me.voice.gguf
```

次の例では2文を同じ声で読みます。`voice` には `{"id":"me"}` と書くこともできます。

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"おはよう。よく眠れた？","voice":"me","instructions":"明るく元気に","seed":3}' \
  -o morning.wav
```

起動時に `~/.local/share/irodori-cpu/voices/` にある `.gguf` ファイルも読み込みます。`me.voice.gguf` なら `"voice":"me.voice.gguf"` と、拡張子まで書きます。`--voices-dir DIR` でフォルダーを変えられます。同じ名前があれば `--add-voice` の指定を使います。`alloy` などの声を使う場合も、その名前で登録してください。

## モデルを選ぶ

2つのモデルを一緒に起動できます。次の例では `model` に `irodori-tts-v5-mf`、`irodori-tts-v5`、または最初のモデルに付けた別名 `tts-1` を指定できます。省くと最初のモデルを使います。

```sh
irodori-cpu serve irodori-tts-v5-mf irodori-tts-v5 --model-alias tts-1=irodori-tts-v5-mf
```

モデルには GGUF ファイルのパスも指定できます。`--threads`、`--precision`、`--low-memory`、`--parallel` は [worker と共通](options.md#コマンドのオプション)です。`--parallel N` では、届いた順に N 個のリクエストを同時に合成します。`--steps 8` のように起動時に指定した値は、全モデルのリクエストの既定値になります。どちらかが受け付けないオプションは、リクエストで指定してください。

- `GET /v1/models` は、読み込んだモデルと別名、登録した声、受け付けるオプションの一覧(`options`、worker の `ready` と同じ形)を返します。`GET /v1/models/tts-1` のように名前を指定すると、そのモデルの情報を返します。
- `GET /health` は、合成中も `{"status":"ok"}` を返します。

## 文章と音声の形式を指定する

`POST /v1/audio/speech` に JSON で `input` と `voice` を送ります。`input` はタグや改行も含めて4096文字までです。1文でモデルのトークン数や音声の長さの上限を超えるときは、真ん中にいちばん近い読点で2つに分けて読みます。読点がなければ空白で分けます。

句点や改行などで文を区切ります。半角の `.`、`!`、`?` は、後ろに空白があるときか文末で区切ります。`[笑い]` や `<whisper>…</whisper>` の途中では区切りません。文ごとに同じ声と乱数の種で合成し、文と文のあいだに0.3秒、段落(改行で区切った部分)のあいだに0.7秒の無音を入れてつなぎます。`none` では文ごとに声が変わることがあるので、複数の文には登録した声が必要です。

`instructions` で話し方を、`speed` で速さを指定します。速さの範囲はモデルのファイルに従います。`voice_caption` など [worker のリクエストのオプション](options.md#リクエストのオプション)も同じ名前で使えます。

[Fast Decoder](options.md#音声を作る-decoder-を選ぶ) の音声をそのまま受け取るには、起動前に `irodori-cpu pull fast-24k` を実行して、リクエストに `"codec_decoder":"fast-24k"` と `"response_format":"pcm"` を入れます。

| `response_format` | 受け取る音声 |
|---|---|
| `mp3`(既定) | 48 kHz の音声を 128 kbps の MP3 にして、最初の文の音声ができたところから順に返します。 |
| `aac` | 48 kHz の音声を 96 kbps 前後の AAC-LC にして、ADTS で順に返します。無音の部分は小さくなります。 |
| `wav` | 48 kHz の WAVE ファイルを、全体ができてから返します。 |
| `pcm` | ヘッダーのない 24 kHz の PCM を、最初の文の音声ができたところから順に返します。`"sample_rate":48000` を加えると 48 kHz になります。 |
| `flac` | 48 kHz の音声を可逆圧縮し、順に返します。 |
| `opus` | 48 kHz の音声を 64 kbps の Opus にして Ogg に入れ、順に返します。 |

どれもモノラルで、`wav`、`pcm`、`flac` は16ビットです。`pcm` は符号付きのリトルエンディアンです。応答の `X-Sample-Rate` でサンプリングレート、`X-Speech-Seed` で使った乱数の種が分かります。エンコーダーはどれも irodori-cpu の中に書いたもので、ほかのライブラリーは使いません。

### SSE で少しずつ受け取る

`stream_format` の既定は `audio` です。`sse` を指定すると、どの形式でも最初の文の音声ができたところから Server-Sent Events で送ります。

```sh
curl -N http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"こんにちは。","voice":"none","response_format":"pcm","stream_format":"sse"}'
```

`speech.audio.delta` の `audio` を1件ずつ base64 から戻し、順につなぐと音声になります。`wav` の場合は先頭のヘッダーで長さを未確定とします。最後の `speech.audio.done` に `seed`、サンプル数 `samples`、終了理由 `stop` が入ります。

## 前の音声の続きを話す

`original_audio` に前の音声の WAVE ファイルを base64 にして入れ、`original_text` にその音声で話している言葉を入れると、同じ声と話し方で `input` を続けて話します。WAVE は16、24、32ビットの整数か32ビットの浮動小数点で、サンプリングレートとチャンネル数は問いません。2つは一緒に渡します。片方だけなら `invalid_argument` を返します。

```sh
printf '{"input":"夕方からは晴れるそうです。","voice":"me","original_text":"今日は朝から雨が降っていました。","original_audio":"%s"}' \
  "$(base64 < before.wav | tr -d '\n')" > request.json
curl --fail-with-body http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' -d @request.json -o after.wav
```

`input` を文に分けて読むときは、最初の文だけが前の音声の続きになります。前の音声の使い方と長さの上限は [worker と同じ](worker.md#前の音声の続きを話す)です。

## 接続を制限する

既定では、このコンピューターからだけ接続できる `127.0.0.1` のポート8080で待ちます。`--host` と `--port` で変更できます。`--port 0` を指定すると、空いているポートを選び、標準エラー出力に番号を書きます。

既定では認証しません。ほかのコンピューターから使うときは、API キーを設定し、TLS を使うプロキシを通してください。サーバー自体は HTTP で通信します。

```sh
irodori-cpu serve irodori-tts-v5-mf --api-key-file ./key.txt --cors-origin https://example.org
```

キーはファイルに1行で書くか、環境変数 `IRODORI_CPU_API_KEY` に設定します。両方あればファイルを使います。設定したら、`/health` を含む各リクエストの `Authorization` ヘッダーに `Bearer`、空白、キーの順で書きます。ブラウザーから別のオリジンに接続する場合は、呼び出すページのオリジンを `--cors-origin` で指定します。複数指定でき、`*` ならどのオリジンも許可します。

## リクエストが通らないとき

HTTP/1.1 で本文の長さを `Content-Length` に指定してください。ヘッダーはリクエスト行を含めて 16 KiB、本文は 16 MiB までです。合成は受け付けた順に1件ずつ行い、接続が切れたらその合成を止めます。同時接続が64件、または処理中と順番待ちの合成が合わせて32件に達すると、新しい接続や合成には HTTP 503 を返します。受け取り中と処理中のリクエストの本文が合わせて 64 MiB を超えるときも、そのリクエストには HTTP 503 を返します。どれもエラーの `code` は `server_busy` なので、少し待ってから送り直してください。

エラーの `param` は該当する項目を示します。値の型や組み合わせが違うと `invalid_argument`、範囲外なら `out_of_range`、受け付けない項目なら `unsupported` を返します。

```json
{"error":{"message":"Give a registered voice to speak several sentences in the same voice","type":"invalid_request_error","param":"voice","code":"invalid_argument"}}
```

送信を始めてから合成に失敗した場合、SSE では最後に `type` が `error` のイベントを返します。音声を直接送っている場合は、転送を途中で打ち切ります。
