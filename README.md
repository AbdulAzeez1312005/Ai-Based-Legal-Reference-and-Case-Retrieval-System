# ⚖️ AI-Based Legal Reference and Case Retrieval

Ask questions about Indian Acts and judgments in plain language and get answers that **cite the source file and page**.

> ⚠️ This is a research tool, not legal advice.

![Chat response with citations](demo/demo-chat-response.jpg)

## 📌 Overview
Finding one provision or ruling usually means searching long documents by hand. This web app takes a natural-language question, retrieves the relevant passages, and generates an answer that shows which file and page it came from, so every answer can be checked.

It also includes sign-in, saved conversations, profile settings, and the option to delete individual chats.

## 📊 At a Glance
| | |
|---|---|
| **Pages indexed** | 2,685 |
| **Documents** | 18 PDFs (Acts, codes, the Constitution, 4 Supreme Court judgments) plus 2 text files |
| **Embedding size** | 384 dimensions |
| **LLM** | qwen2.5:7b (local, via Ollama) |

## 🖼️ Screenshots

| Sign up | Create account |
|---|---|
| ![Sign up](demo/demo-signup.jpg) | ![Create account](demo/demo-create-account.jpg) |

| Chat | Answer with citations |
|---|---|
| ![Chat](demo/demo-chat.jpg) | ![Chat response](demo/demo-chat-response.jpg) |

| Profile |
|---|
| ![Profile](demo/demo-profile.jpg) |

## ⚙️ How It Works
This project uses **retrieval-augmented generation (RAG)**: it first finds relevant passages, then asks a language model to answer only from them.

1. **Ingestion:** reads each file, cleans the PDF text, detects provision headings, and splits the text into chunks of up to **1,200 characters with 180 characters of overlap**, preferring paragraph and sentence breaks. Source, page and provision details travel with every chunk. PDF, text, Word and HTML files are supported.
2. **Embedding:** chunks are embedded with `all-MiniLM-L6-v2` (384 dimensions) and stored in **Pinecone**, compared by cosine similarity. Semantic matches scoring below **0.4** are dropped.
3. **Retrieval:**
   - If the question names a section or article, the app looks up that **exact provision** first.
   - Otherwise it searches **by meaning**.
   - If a section number matches several Acts and the question gives no other clue, the app asks which one you mean.
4. **Generation:** the retrieved passages go to `qwen2.5:7b`, run locally through **Ollama** at a low temperature of 0.1.
5. **Citations:** the citation list under each answer is built from the **retrieval records**, not copied from the model's text.

### Why retrieval instead of asking a model directly or fine-tuning?
Answers can be traced to a page, and new documents can be added by indexing them instead of retraining.

## 🛠️ Tech Stack
- **Backend:** Python, Flask, SQLite
- **Frontend:** React, Vite
- **Retrieval:** Sentence Transformers, Pinecone
- **LLM:** Ollama (qwen2.5:7b)

## ✅ Evaluation
The repository includes unit tests for the API and the retrieval pipeline. No accuracy benchmark on a labelled question set has been published yet, so no accuracy figure is quoted here.

## 🚧 Limitations
- Answers are only as good as the indexed documents.
- Amendments need fresh ingestion.
- Ingestion adds vectors but does not remove old ones.
- A local 7B model needs several gigabytes of memory.

## 🔭 Next Steps
- Build a labelled question set to measure retrieval hit rate and citation accuracy
- Add a re-ranking model
- Let users upload their own documents

## 🚀 Run Locally
```bash
# 1. Clone the repo
git clone https://github.com/AbdulAzeez1312005/Ai-Based-Legal-Reference-and-Case-Retrieval-System.git
cd Ai-Based-Legal-Reference-and-Case-Retrieval-System

# 2. Install dependencies
pip install -r requirements.txt

# 3. Pull the local model
ollama pull qwen2.5:7b

# 4. Add your keys (e.g. Pinecone) to a .env file
# PINECONE_API_KEY=your_key_here

# 5. Index the documents, then start the app
# [add your actual ingest command]
# [add your actual run command]
```

## 👤 Author
**Abdul Azeez** · MSc Data Science, Northumbria University
[LinkedIn](https://www.linkedin.com/in/abdul-azeez-a07714271/)
