# worker のプロトコル

`irodori-cpu worker MODEL` は、標準入力から JSON を1行に1つずつ読み、標準出力に1行に1つずつ答えます。形式は speech.cpp の `speech worker` の音声合成と同じです。動作の記録は標準エラー出力に書きます。

## 起動したとき

モデルを読み終えると、`ready` の行を1つ書きます。

```json
{"type":"ready","protocol":4,"defaults":{"steps":8},"model":{"name":"Irodori-TTS-v5-Small-MF","sample_rate":48000,"voices":["me","none"],"low_memory":false,"precision":"int8","parallel":1,"options":[{"name":"steps","type":"int","default":4,"minimum":1,"maximum":2147483647},...]}}
```

`defaults` はコマンドラインで指定したリクエストのオプション、`voices` は使える声の名前、`low_memory` は `--low-memory` を付けて起動したかどうか、`precision` は `--precision` の値、`parallel` は `--parallel` の値です。`options` は、このモデルが受け付けるリクエストのオプションの名前、型(`string`、`int`、`float`、`bool`)、既定値、範囲(`minimum` か `exclusive_minimum` と `maximum`)、選択肢(`choices`)の一覧で、speech.cpp のモデル情報と同じ形です。モデルを読めなかったときやコマンドラインのオプションが受け付けられないときは、`ready` の代わりに `fatal` の行を書いて終わります。

```json
{"type":"fatal","error":{"code":"unsupported","option":"voice_caption","message":"..."}}
```

## リクエスト

```json
{"type":"synthesize","id":"1","text":"こんにちは。","voice":"me","seed":3,"instructions":"明るく元気な話し方"}
```

`id`(文字列)、`text`、`voice` が必要で、ほかの項目は [options.md](options.md) のリクエストのオプションです。リクエストは受け取った順に1つずつ処理します。`--parallel N` で起動すると、受け取った順に N 個まで同時に合成し、終わったものから答えます。答えは `id` で対応づけてください。

`text` は、ふつうは1回で合成します。長すぎて1回では合成できないときは、行ごとに段落として分け、さらに文に分けて、文ごとに同じ乱数の種で合成します。文と文のあいだには0.3秒、段落のあいだには0.7秒の無音を入れます。1文でも長すぎるときは、真ん中にいちばん近い読点で2つに分けます。読点がなければ空白で分けます。分けた音声は、間を空けずにつなぎます。`voice` が `none` だと分けた部分ごとに声が変わってしまうので、分ける必要がある文章は `invalid_argument` で断ります。`{"type":"cancel","id":"1"}` は読み飛ばします。`{"type":"info","id":"2"}` には、`ready` と同じ `defaults` と `model` を入れた `end` の行で答えます。

## 答え

音声は `chunk` の行で送ります。文全体のサンプリングが終わると、codec ができたところから順に、1行に1秒分(48000サンプル)まで入れて送ります。そのため、最初の音声は文全体ができる前に届きます。`pcm` は16ビット符号付き、リトルエンディアン、モノラルのサンプルを base64 にしたもので、サンプリングレートは `ready` の `sample_rate` です。

```json
{"type":"chunk","id":"1","seq":0,"pcm":"..."}
{"type":"end","id":"1","seed":3,"samples":91200,"stop":"complete","frames":48,"text_seconds":0.05,"sampling_seconds":0.31,"codec_seconds":0.62,"stages":{...}}
```

`end` は、使った乱数の種、サンプル数、各段階にかかった時間を返します。リクエストを処理できなかったときは、`chunk` と `end` の代わりに `error` の行を1つ書き、次のリクエストを待ちます。

```json
{"type":"error","id":"1","error":{"code":"invalid_argument","option":"voice","message":"no voice named you was added"}}
```

`code` は speech.cpp と同じで、`invalid_argument`(型や選択肢が違う)、`out_of_range`(範囲の外)、`unsupported`(このモデルや irodori-cpu が受け付けない)、`internal`(それ以外)のいずれかです。`option` はエラーの原因になった項目の名前です。
