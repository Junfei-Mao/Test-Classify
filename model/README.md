# Model Directory

这个目录用于放置导出的 Hugging Face 文本分类模型文件。

当前仓库为了控制体积，默认不包含完整权重。推理前请将训练后导出的文件放回此目录，例如：

- `config.json`
- `tokenizer.json`
- `tokenizer_config.json`
- `special_tokens_map.json`
- `vocab.txt`
- `labels.json`
- `model.safetensors` 或 `pytorch_model.bin`

如果缺少权重文件，`app.py` 仍然可以启动，但接口会返回模型未就绪的提示。
