# bot.py - Versión para Render.com con Flask + polling en segundo plano
import os
import re
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import warnings
import threading
import time
from flask import Flask, request, jsonify
import logging

warnings.filterwarnings('ignore')

# Configurar logging para Render
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================
# CLASE DEL CHATBOT RAG
# ============================================

class ChatbotTransferenciaVehicular:
    def __init__(self):
        self.knowledge_base = ""
        self.chunks = []
        self.embeddings = None
        self.index = None
        self.model = None
        self.chunk_size = 500
        self.overlap = 50
        self.is_initialized = False
        
    def load_knowledge_from_string(self, text_content):
        """Carga conocimiento desde string"""
        self.knowledge_base = text_content
        logger.info(f"Conocimiento cargado: {len(self.knowledge_base)} caracteres")
        return True
    
    def clean_text(self, text):
        text = re.sub(r'\n\s*\n', '\n', text)
        text = re.sub(r' +', ' ', text)
        text = '\n'.join(line.strip() for line in text.split('\n'))
        text = re.sub(r'[^\w\s\u00C0-\u00FFáéíóúñÑ.,;:()¿?¡!-]', '', text)
        return text.strip()
    
    def chunk_text(self, text):
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = min(start + self.chunk_size, text_length)
            if end < text_length:
                last_space = text.rfind(' ', start, end)
                last_newline = text.rfind('\n', start, end)
                last_break = max(last_space, last_newline)
                if last_break > start:
                    end = last_break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start = end - self.overlap if end < text_length else end
        
        logger.info(f"Texto dividido en {len(chunks)} fragmentos")
        return chunks
    
    def initialize_model(self):
        logger.info("Cargando modelo sentence-transformers...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        logger.info("Modelo cargado")
    
    def create_embeddings(self):
        logger.info("Generando embeddings...")
        self.embeddings = self.model.encode(self.chunks, show_progress_bar=False)
        logger.info(f"Embeddings generados: {self.embeddings.shape}")
        return self.embeddings
    
    def create_faiss_index(self):
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(self.embeddings.astype('float32'))
        logger.info(f"Índice FAISS creado con {self.index.ntotal} vectores")
        self.is_initialized = True
    
    def prepare_knowledge_base(self, text_content):
        """Prepara toda la base de conocimiento"""
        self.load_knowledge_from_string(text_content)
        cleaned_text = self.clean_text(self.knowledge_base)
        self.chunks = self.chunk_text(cleaned_text)
        
        if not self.chunks:
            raise Exception("No se pudieron generar fragmentos del texto")
        
        self.initialize_model()
        self.create_embeddings()
        self.create_faiss_index()
        logger.info("Base de conocimiento preparada exitosamente!")
    
    def search_similar_chunks(self, query, k=3):
        query_embedding = self.model.encode([query])
        distances, indices = self.index.search(query_embedding.astype('float32'), k)
        
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx != -1:
                results.append({
                    'chunk': self.chunks[idx],
                    'similarity_score': float(1 / (1 + distance)),
                    'distance': float(distance)
                })
        return results
    
    def is_relevant_context(self, results, threshold=0.3):
        if not results:
            return False
        return results[0]['similarity_score'] >= threshold
    
    def is_off_topic(self, query):
        topic_keywords = [
            'transferencia', 'dominio', 'vehículo', 'auto', 'carro', 'matrícula', 'registro',
            'compraventa', 'compra', 'venta', 'automotor', 'ANT', 'agencia nacional',
            'tránsito', 'vehicular', 'propietario', 'cedulación', 'factura', 'comprador',
            'vendedor', 'notaría', 'legalización', 'impuesto', 'patente', 'matriculación'
        ]
        
        query_lower = query.lower()
        if any(keyword in query_lower for keyword in topic_keywords):
            return False
        
        if len(query.split()) < 3:
            return True
        return False
    
    def generate_response(self, query):
        if not self.is_initialized:
            return "⚠️ El sistema aún no está inicializado."
        
        if self.is_off_topic(query):
            return "No dispongo de información sobre esa consulta dentro del dominio de transferencia de vehículos."
        
        similar_chunks = self.search_similar_chunks(query, k=3)
        
        if not similar_chunks or not self.is_relevant_context(similar_chunks):
            return "No dispongo de información sobre esa consulta dentro del dominio de transferencia de vehículos."
        
        context = "\n\n".join([chunk['chunk'] for chunk in similar_chunks])
        
        context_lines = context.split('\n')
        relevant_info = []
        for line in context_lines[:10]:
            if line.strip() and len(line) > 10:
                relevant_info.append(line.strip())
        
        if relevant_info:
            response = "📋 Basado en la información disponible:\n\n"
            response += "\n".join(relevant_info[:5])
            response += "\n\n💡 Para más detalles específicos, consulta con la ANT (Agencia Nacional de Tránsito) de Ecuador."
        else:
            response = "No dispongo de información sobre esa consulta dentro del dominio de transferencia de vehículos."
        
        return response


# ============================================
# BASE DE CONOCIMIENTO (puedes ampliarla)
# ============================================

KNOWLEDGE_TEXT = """
TRANSFERENCIA DE DOMINIO VEHICULAR EN ECUADOR

La transferencia de dominio vehicular es el trámite mediante el cual se cambia la titularidad de un vehículo en el registro de la ANT (Agencia Nacional de Tránsito).

DOCUMENTOS NECESARIOS:
- Cédula de identidad del comprador y vendedor (original y copia)
- Certificado de empadronamiento del vehículo
- Factura original de compraventa
- Pago de matrícula del año en curso
- Revisión técnico-mecánica vigente
- SOAT vigente

COSTOS:
El costo de transferencia es aproximadamente $45 más el valor del impuesto del 1% del avalúo del vehículo.

DÓNDE REALIZAR EL TRÁMITE:
En las oficinas de la ANT a nivel nacional o en línea a través del portal de servicios ciudadanos.

PLAZO:
El comprador tiene 30 días hábiles después de la compra para realizar la transferencia.

MULTAS:
No realizar la transferencia dentro del plazo genera multas desde $50 hasta $200.
"""


# ============================================
# INICIALIZACIÓN DEL CHATBOT
# ============================================

chatbot = ChatbotTransferenciaVehicular()
chatbot.prepare_knowledge_base(KNOWLEDGE_TEXT)

# ============================================
# APLICACIÓN FLASK (para mantener el bot vivo)
# ============================================

app = Flask(__name__)

@app.route('/')
def home():
    return jsonify({
        'status': 'ok',
        'message': 'Chatbot de Transferencia Vehicular Ecuador está funcionando',
        'initialized': chatbot.is_initialized,
        'chunks': len(chatbot.chunks)
    })

@app.route('/health')
def health():
    """Endpoint para health checks de Render"""
    return jsonify({
        'status': 'healthy',
        'initialized': chatbot.is_initialized,
        'timestamp': time.time()
    })

@app.route('/webhook', methods=['POST'])
def webhook():
    """Endpoint alternativo si se quiere usar webhook"""
    return jsonify({'status': 'ok'})


# ============================================
# INICIALIZAR TELEGRAM BOT EN HILO SEPARADO
# ============================================

def run_telegram_bot():
    """Ejecuta el bot de Telegram en un hilo separado"""
    from telegram import Update
    from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
    
    TELEGRAM_TOKEN = os.environ.get('TELEGRAM_TOKEN')
    
    if not TELEGRAM_TOKEN:
        logger.error("TELEGRAM_TOKEN no configurado. El bot no funcionará.")
        return
    
    async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
        await update.message.reply_text(
            "🚗 ¡Bienvenido al Chatbot de Transferencia de Dominio Vehicular en Ecuador!\n\n"
            "Soy un asistente especializado en responder preguntas sobre:\n"
            "✅ Transferencia de dominio vehicular\n"
            "✅ Requisitos para compra/venta de vehículos\n"
            "✅ Trámites en la ANT (Agencia Nacional de Tránsito)\n\n"
            "Escribe tu consulta y te ayudaré."
        )
    
    async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        await update.message.reply_text(
            "📚 Puedes preguntarme sobre:\n"
            "• Documentos necesarios\n"
            "• Costos y tiempos\n"
            "• Dónde realizar el trámite\n"
            "• Plazos y multas"
        )
    
    async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
        user_message = update.message.text
        response = chatbot.generate_response(user_message)
        await update.message.reply_text(response)
    
    # Crear la aplicación
    application = Application.builder().token(TELEGRAM_TOKEN).build()
    
    # Añadir handlers
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    
    # Iniciar polling
    logger.info("Iniciando bot de Telegram en modo polling...")
    application.run_polling(allowed_updates=Update.ALL_TYPES)


# Iniciar el bot de Telegram en un hilo separado
bot_thread = threading.Thread(target=run_telegram_bot, daemon=True)
bot_thread.start()
logger.info("Hilo del bot de Telegram iniciado")

# ============================================
# EJECUTAR FLASK
# ============================================

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8000))
    logger.info(f"Iniciando servidor Flask en puerto {port}")
    app.run(host='0.0.0.0', port=port)