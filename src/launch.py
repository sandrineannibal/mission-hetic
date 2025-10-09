#!/usr/bin/env python3
import uvicorn
from pyngrok import ngrok
import threading
import time

# Change le port si 8000 ne marche pas
PORT = 8000

def start_api():
    uvicorn.run("api:app", host="0.0.0.0", port=PORT, log_level="info")

def simple_deploy():
    print("🚀 Démarrage de l'API HETIC...")
    
    # Démarre l'API
    api_thread = threading.Thread(target=start_api, daemon=True)
    api_thread.start()
    time.sleep(3)
    
    # Ouvre le tunnel ngrok
    public_url = ngrok.connect(PORT, bind_tls=True)
    ngrok_url = public_url.public_url
    
    print(f"\n✅ SUCCÈS !")
    print(f"📍 URL locale: http://localhost:{PORT}")
    print(f"🌐 URL publique: {ngrok_url}")
    print(f"🎯 Endpoint pour le challenge: {ngrok_url}/api/predict")
    
    print("\n🛑 Appuie sur Ctrl+C pour arrêter")
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n🔴 Arrêt...")
        ngrok.disconnect()

if __name__ == "__main__":
    simple_deploy()