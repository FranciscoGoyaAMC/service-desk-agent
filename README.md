# 📌 Service Desk Agent com LangChain e Gemini

Este projeto foi desenvolvido durante a **Imersão de Agentes de IA da Alura**, com o objetivo de construir um **Agente de Service Desk** que realiza a triagem de solicitações, consulta documentos internos em PDF e abre chamados de acordo com as políticas da empresa.

---

## 🚀 Funcionalidades

* Processa solicitações de colaboradores via **LLM (Gemini)**.
* Classifica a urgência e a categoria do chamado.
* Consulta políticas internas da empresa (em PDF).
* Abre chamados automaticamente conforme regras definidas.
* Workflow estruturado em nós usando `StateGraph` do LangChain.

---

## 🛠️ Tecnologias Utilizadas

* [Python 3.10+](https://www.python.org/)
* [LangChain](https://www.langchain.com/)
* [Google Generative AI (Gemini)](https://ai.google.dev/)
* [PyMuPDF](https://pymupdf.readthedocs.io/en/latest/)
* [python-dotenv](https://pypi.org/project/python-dotenv/)

---

## 📂 Estrutura do Projeto

```
.
├── DocumentosPDFPoliticaEmpresa/
│   ├── PoliticadeReembolsos(ViagenseDespesas).pdf
│   ├── PoliticadeUsodeE-maileSegurançadaInformacao.pdf
│   └── PoliticasdeHomeOffice.pdf
├── service_desk_agent.py   # Código principal
├── requirements.txt        # Dependências do projeto
└── README.md               # Este arquivo
```

---

## ⚙️ Instalação

1. Clone este repositório:

   ```bash
   git clone https://github.com/FranciscoGoyaAMC/service-desk-agent.git
   cd service-desk-agent
   ```

2. Crie e ative um ambiente virtual:

   ```bash
   python -m venv venv
   source venv/bin/activate   # Linux/Mac
   venv\Scripts\activate      # Windows
   ```

3. Instale as dependências:

   ```bash
   pip install -r requirements.txt
   ```

---

## 🔑 Configuração da API Key

O projeto utiliza o **Google Gemini** como LLM. Para configurar:

1. Crie um arquivo `.env` na raiz do projeto.
2. Adicione sua chave de API:

   ```ini
   GEMINI_API_KEY=sua_chave_aqui
   ```

---

## ▶️ Execução

Execute o script principal:

```bash
python service_desk_agent.py
```

---

## 📖 Como Funciona

1. O usuário envia uma solicitação.
2. O agente classifica a urgência e identifica a categoria.
3. O sistema consulta documentos em PDF para validar políticas.
4. O agente abre ou não um chamado, retornando a resposta final.

---

## ✨ Créditos

Este projeto foi desenvolvido durante a **Imersão de Agentes de IA da Alura (2025)**, como prática de integração entre **LLMs, LangChain e workflows de agentes**.
