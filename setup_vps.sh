#!/bin/bash

# سكربت التثبيت التلقائي لبوت التداول المطور (MEXC)
# مخصص لسيرفرات Ubuntu 22.04+

echo "🚀 بدء عملية تجهيز السيرفر وتثبيت البوت..."

# 1. تحديث النظام وتثبيت المتطلبات الأساسية
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3-pip python3-venv git screen curl

# 2. إنشاء بيئة عمل افتراضية (Virtual Environment)
cd /home/ubuntu/Trading-bot
python3 -m venv venv
source venv/bin/activate

# 3. تثبيت المكتبات اللازمة
pip install --upgrade pip
pip install -r requirements.txt

# 4. إنشاء ملف .env إذا لم يكن موجوداً
if [ ! -f .env ]; then
    echo "⚠️ ملف .env غير موجود، يرجى إدخال مفاتيح API الخاصة بك:"
    read -p "MEXC API KEY: " api_key
    read -p "MEXC API SECRET: " api_secret
    echo "MEXC_API_KEY=$api_key" > .env
    echo "MEXC_API_SECRET=$api_secret" >> .env
    echo "✅ تم إنشاء ملف .env بنجاح"
fi

# 5. إعداد نظام التشغيل التلقائي (Systemd Service)
# هذا يضمن إعادة تشغيل البوت تلقائياً في حال تعطل السيرفر
echo "⚙️ إعداد نظام التشغيل التلقائي (Systemd)..."
sudo bash -c "cat > /etc/systemd/system/trading-bot.service <<EOF
[Unit]
Description=Trading Bot Service
After=network.target

[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu/Trading-bot
ExecStart=/home/ubuntu/Trading-bot/venv/bin/python3 bot.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF"

# 6. تفعيل الخدمة وتشغيلها
sudo systemctl daemon-reload
sudo systemctl enable trading-bot.service
sudo systemctl start trading-bot.service

echo "✅ اكتمل التثبيت بنجاح!"
echo "📊 لمتابعة سجلات البوت (Logs)، استخدم الأمر التالي:"
echo "sudo journalctl -u trading-bot.service -f"
echo "--------------------------------------------------"
