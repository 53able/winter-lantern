<img src="assets/icon.svg" width="64" height="64" alt="">

# Winter Lantern

Python と NumPy で描く、ターミナルの冬景色です。ガラスのランタンの中で雪が降り、オーロラと窓明かりが揺れます。ライトショーでは、色とりどりの火花がランタンの中に広がります。

## 実行

Python 3.10 以降に対応しています。ANSI 24 ビットカラー対応のターミナルで、リポジトリのルートから実行します。等幅フォントを使い、ウインドウを広げると文字の細部まで見えます。

```sh
uv run lantern.py         # 雪夜のランタン
uv run lantern.py --show  # ライトショー
uv run santa.py           # 湖の上を飛ぶサンタクロース
```

`uv` が NumPy を用意します。停止は Ctrl+C です。短い動作確認には `--frames 3` を指定できます。

## ライセンス

[MIT](LICENSE)

Created in [T3 Code](https://t3.codes).
