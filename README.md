# Chat PyGPT - RAG com Streamlit 📄

Este projeto é um assistente virtual capaz de ler arquivos PDF e responder perguntas com base no conteúdo deles (RAG - Retrieval Augmented Generation), utilizando a API da OpenAI.

## 🚀 Tecnologias Usadas

- **Python**
- **Streamlit** (Interface Web)
- **LangChain** (Framework de LLM)
- **ChromaDB** (Banco de dados vetorial)
- **OpenAI API** (Modelos GPT-3.5 e GPT-4)

## 📦 Como rodar o projeto

1. Clone o repositório:
   ```bash
   git clone [https://github.com/SEU_USUARIO/NOME_DO_REPO.git](https://github.com/SEU_USUARIO/NOME_DO_REPO.git)

2. Instale as dependências:
pip install -r requirements.txt

3. Configure as variáveis de ambiente:
Crie um arquivo .env na raiz do projeto.
Adicione sua chave da OpenAI:
OPENAI_API_KEY=sk-sua-chave-aqui

4. Execute o app:
streamlit run app.py
Funcionalidades
Upload de múltiplos PDFs.
Processamento e "chunking" de texto.
Seleção de modelos (GPT-3.5, GPT-4, etc).
Chat interativo com histórico.

