## Serve a model

`apr serve` exposes an OpenAI-style chat completions endpoint:

```text
apr serve run Qwen/Qwen2.5-Coder-0.5B-Instruct --port 18080 &

curl -sf localhost:18080/v1/chat/completions -H content-type:application/json \
  -d '{"model":"Qwen/Qwen2.5-Coder-0.5B-Instruct","messages":[{"role":"user","content":"What is 2+2?"}]}'
```

Wait until the server answers on `/health` before the first request. It runs until you stop it (`kill %1`).
