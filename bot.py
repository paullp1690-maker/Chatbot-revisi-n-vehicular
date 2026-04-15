# bot.py - Versión con Webhook para Render
import os
import re
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import warnings
from flask import Flask, request, jsonify
import logging

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================
# CLASE DEL CHATBOT RAG (igual que antes)
# ============================================

class ChatbotTransferenciaVehicular:
    # ... (mantén toda la clase igual que en tu código actual)
    def __init__(self):
        self.knowledge_base = ""
        self.chunks = []
        self.embeddings = None
        self.index = None
        self.model = None
        self.chunk_size = 500
        self.overlap = 50
        self.is_initialized = False
        
    # ... (todos los métodos de la clase)
    # Incluye: clean_text, chunk_text, initialize_model, 
    # create_embeddings, create_faiss_index, prepare_knowledge_base,
    # search_similar_chunks, is_relevant_context, is_off_topic, generate_response

# ============================================
# CONOCIMIENTO (ejemplo)
# ============================================

KNOWLEDGE_TEXT = """
TRANSFERENCIA DE DOMINIO VEHICULAR EN ECUADOR

DOCUMENTOS NECESARIOS:
- Cédula del comprador y vendedor
- Certificado de empadronamiento
- Factura original
- Revisión técnico-mecánica vigente
- SOAT vigente

COSTOS: $45 + 1% del avalúo del vehículo
PLAZO: 30 días hábiles
MULTAS: $50 a $200 por no transferir a tiempo
"""

# ============================================
# INICIALIZAR CHATBOT
# ============================================

chatbot = ChatbotTransferenciaVehicular()
chatbot.prepare_knowledge_base(KNOWLEDGE_TEXT)

# ============================================
# CONFIGURAR FLASK + WEBHOOK
# ============================================

app = Flask(__name__)
TOKEN = os.environ.get('TELEGRAM_TOKEN')
WEBHOOK_URL = os.environ.get('RENDER_EXTERNAL_URL')  # Render asigna esto automáticamente

from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes

# Crear la aplicación de Telegram SIN polling
telegram_app = Application.builder().token(TOKEN).build()

# Definir handlers
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🚗 ¡Bienvenido! Soy el chatbot de Transferencia de Dominio Vehicular en Ecuador.\n"
        "Escribe tu consulta sobre transferencia de vehículos."
    )

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "📚 Puedo responder preguntas sobre:\n"
        "• Documentos necesarios\n"
        "• Costos y plazos\n"
        "• Dónde realizar el trámite\n"
        "• Multas por no transferir"
    )

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_message = update.message.text
    response = chatbot.generate_response(user_message)
    await update.message.reply_text(response)

# Registrar handlers
telegram_app.add_handler(CommandHandler("start", start))
telegram_app.add_handler(CommandHandler("help", help_command))
telegram_app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

# Inicializar la aplicación
async def setup_webhook():
    await telegram_app.initialize()
    await telegram_app.start()
    await telegram_app.bot.set_webhook(url=f"{WEBHOOK_URL}/webhook")

# Endpoint del webhook
@app.route('/webhook', methods=['POST'])
async def webhook():
    if not telegram_app.running:
        await telegram_app.initialize()
        await telegram_app.start()
    
    update = Update.de_json(request.get_json(force=True), telegram_app.bot)
    await telegram_app.process_update(update)
    return 'OK', 200

@app.route('/')
def home():
    return jsonify({'status': 'ok', 'message': 'Bot funcionando con webhook'})

@app.route('/health')
def health():
    return jsonify({'status': 'healthy'})

# ============================================
# EJECUCIÓN
# ============================================

if __name__ == '__main__':
    import asyncio
    
    if TOKEN and WEBHOOK_URL:
        asyncio.run(setup_webhook())
        logger.info(f"Webhook configurado en {WEBHOOK_URL}/webhook")
    
    port = int(os.environ.get('PORT', 8000))
    app.run(host='0.0.0.0', port=port)
