#!/usr/bin/env bash
# Run ON the EC2 server, from /home/ubuntu/chatbot, after uploading the project
# (including .env, chroma_db/ and docs.json).
set -e
APP=/home/ubuntu/chatbot
cd "$APP"

sudo apt-get update
sudo apt-get install -y python3-venv python3-pip nginx

# 2 GB swap: a 1 GB micro instance cannot hold torch + the model otherwise
if ! swapon --show | grep -q swapfile; then
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# download the embedding model once, now, instead of on the first request
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

sudo cp deploy/chatbot.service /etc/systemd/system/chatbot.service
sudo cp deploy/nginx.conf /etc/nginx/sites-available/chatbot
sudo ln -sf /etc/nginx/sites-available/chatbot /etc/nginx/sites-enabled/chatbot
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t
sudo systemctl restart nginx
sudo systemctl daemon-reload
sudo systemctl enable --now chatbot
echo "Done. Open http://<your-ec2-public-ip>/"
