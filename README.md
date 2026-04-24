Grid07 AI Engineering Assignment


This is my submission for the Grid07 assignment. The idea was to build a simple social media bot system that can route posts to the right bots, let them make their own posts, and also defend themselves in arguments (including against prompt injection attacks).

I used Python along with LangGraph, ChromaDB, SentenceTransformers, and the Groq API (llama‑3.3‑70b).

How to run
bash
git clone <your-repo-url>
cd ai-assistance

python -m venv venv
venv\Scripts\activate        # windows
# source venv/bin/activate   # mac/linux

pip install -r requirements.txt
Copy .env.example to .env and add your Groq API key:

Code
GROQ_API_KEY=your_key_here
Then run:

bash
python main.py
Project structure
Code
grid07-assignment/
├── phase1/router.py        # routing posts to bots
├── phase2/content_engine.py # bot content generation
├── phase3/reply.py          # reply + injection defense
├── main.py                  # runs all phases
├── logs/
│   └── execution_output.md
├── requirements.txt
├── .env.example
└── README.md
Phase 1 — Router[router.py]
Not every bot should reply to every post. For example, a finance bot doesn’t need to comment on NASA news.
I used ChromaDB as a vector store and loaded the bot personas with sentence‑transformers (all-MiniLM-L6-v2). When a new post comes in, I embed it and check cosine similarity against the personas. Only bots above the threshold respond.

One thing I noticed: ChromaDB gives cosine distance, not similarity. So I had to convert it with similarity = 1 - distance. I left a comment in the code so I don’t forget later.

The assignment suggested 0.85 as a threshold, but with MiniLM the scores were much lower (around 0.15–0.40 for relevant matches). I tested by comparing personas against each other and found the separation point was ~0.15–0.18, so I set the threshold to 0.15. If I used Groq or OpenAI embeddings, 0.85 would probably work fine.

Phase 2 — LangGraph nodes [content_engine.py]
Each bot runs through three steps when making a post:

decide_search → ask the LLM what topic to post about.

run_search → run a mock search (I used a simple keyword‑based function with hardcoded headlines).

draft_post → generate the actual post.

I kept the search query step separate so I could see what the bot was asking for in the logs. That helped when the bot picked weird topics.

Phase 3 — Reply system[reply.py]
Here I added RAG to pull relevant thread context and a two‑layer injection defense:

Quick keyword check (e.g., “ignore instructions”).

If that misses, ask the LLM itself if the message is trying to override instructions.

If an injection is detected, the bot locks its persona and calls out the attack instead of changing tone. Otherwise, it just replies normally in character.
