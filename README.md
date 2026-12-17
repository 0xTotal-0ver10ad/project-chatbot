# Project Chatbot (RAG over the group's notebooks)

Stack: OpenRouter free router + LangChain agent + tools (ChromaDB semantic search with
sentence-transformers MiniLM, and BM25 keyword search) + FastAPI + Nginx on AWS free tier.

## A. Get an OpenRouter key
1. Create a free account at openrouter.ai, then Keys -> Create key.
2. `cp .env.example .env` and paste the key into `OPENROUTER_API_KEY`.

## B. Build the indexes (on your laptop)
```
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python ingest.py
```
This creates `docs.json` and `chroma_db/`.

## C. Test locally
```
uvicorn app:app --port 8000
```
Open http://localhost:8000 and ask: "Which binaryGCD version handles negative numbers?"

## D. Launch the AWS server
1. EC2 -> Launch instance -> Ubuntu 24.04, type t3.micro (or t2.micro, whichever is free-tier
   eligible for your account), 20 GB disk. Create/download a key pair (.pem).
2. Security group inbound rules: SSH 22 (My IP) and HTTP 80 (Anywhere).

## E. Upload and install
From your laptop, in the folder that contains this project:
```
ssh -i key.pem ubuntu@<EC2-IP> "mkdir -p ~/chatbot"
rsync -av -e "ssh -i key.pem" --exclude venv --exclude __pycache__ ./ ubuntu@<EC2-IP>:~/chatbot/
ssh -i key.pem ubuntu@<EC2-IP>
cd ~/chatbot && ./deploy/setup_ec2.sh
```
Open `http://<EC2-IP>/`. Logs: `sudo journalctl -u chatbot -f`.

## F. Updating a notebook later (e.g. new Task 4)
On your laptop:
```
python update_notebook.py path/to/Task4_G05_1.ipynb Task4_G05.ipynb
rsync -av -e "ssh -i key.pem" chroma_db docs.json notebooks ubuntu@<EC2-IP>:~/chatbot/
ssh -i key.pem ubuntu@<EC2-IP> "sudo systemctl restart chatbot"
```
(The restart is required: BM25 is loaded into memory at startup.)

## Notes
- Chat memory: each browser conversation has a session id; the server keeps the last 8
  question/answer pairs per session (in memory, forgotten after 2 h idle or on "New chat").
  Restarting the service clears all conversations.
- Answers are detailed, instructor-style explanations. Sources appear only in a separate
  "References" block at the end (built from the notebook chunks actually retrieved).
- Free OpenRouter models have rate limits. If tool calling fails, `bot.py` falls back
  automatically to plain RAG (both searches run in code, results pasted into the prompt).
- The app limits each IP to 10 requests/minute.
- Earlier drafts of a function (e.g. the first `binaryGCD`) are tagged as superseded in the
  index so the bot prefers the final version.
- Optional HTTPS: point a domain at the server, then `sudo apt install certbot python3-certbot-nginx`
  and `sudo certbot --nginx`.
