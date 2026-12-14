# Harry Potter Book Bot ⚡ – a RAG chatbot

A chatbot that answers questions about the first book, *Harry Potter and the Philosopher's Stone*. It uses **Retrieval-Augmented Generation (RAG)**: for each question, the bot searches the book for the most relevant passages and answers **only from those passages**. It does not rely on what the language model already knows.

We built it in the final weeks of the WBS Coding School Data Science Bootcamp. We tested **8 bot configurations** with the same set of questions to see what this kind of bot does well and where it fails.

## How it works

```
Book text ──► split into chunks ──► embeddings ──► vector index (saved to disk)
                                                          │
User question ──► embed question ──► find top-5 similar chunks
                                                          │
                       chunks + question + chat history ──► LLM (Groq) ──► answer
```

1. **Clean** the raw book text: remove page headers, straighten quotes, join hard-wrapped lines (~78,000 words).
2. **Chunk** it with `SentenceSplitter` (400 tokens, 80 overlap). MiniLM only reads ~256 word-pieces, so the chunks have to stay small. Otherwise the end of each chunk is never embedded.
3. **Embed** each chunk with `sentence-transformers/all-MiniLM-L6-v2` and save the LlamaIndex vector index to disk.
4. **Retrieve** the 5 most similar chunks for each question.
5. **Generate** a short answer with `openai/gpt-oss-120b` on Groq (temperature 0.1). System prompts tell the model to answer only from the context, to link a character's different names, and to say "I don't know" when nothing relevant is found.
6. **Chat** through a Gradio web app, with conversation memory (`ChatMemoryBuffer`, 1,000 tokens).

## Demo

![Harry Potter Book Bot demo](demo.gif)

## Results

### What works well

**Single facts found in one short passage.** The answers were stable across all 8 configurations:

| Question | Bot answer |
|---|---|
| Which firm does Mr. Dursley work at? | Director of Grunnings, a firm that makes drills ✅ |
| What is the address of Mr. and Mrs. Dursley? | Number 4, Privet Drive ✅ |
| How much neck does Mrs. Dursley have? | Nearly twice the usual amount of neck ✅ |

**Questions that need information from several chunks** were also answered well:

- *"Who is Harry Potter?"* → a famous boy who finds out he is a wizard and is about to attend Hogwarts.
- *"Where is the Philosopher's Stone?"* → it belongs to Nicolas Flamel and is guarded at Hogwarts, first by Fluffy and then by the Mirror of Erised.

**Characters with different names.** At first the bot could not answer *"What is the address of Harry Potter's aunt and uncle?"*. The book mostly calls them *Mr. and Mrs. Dursley*, so retrieval did not link the two. A single system prompt fixed this:

```python
ChatMessage(role=MessageRole.SYSTEM,
            content="The same character can be called by different names (e.g. Mrs. Dursley = Aunt Petunia, "
                    "Mr. Dursley = Uncle Vernon). Use the previous conversation to connect them.")
```

After that, both *"What is the address of Harry Potter's aunt and uncle?"* and *"How much neck does Harry's aunt have?"* were answered correctly. **A clear system prompt can fix odd behaviour as long as the behaviour is systematic.**

### Where it struggles

- **Some simple facts.** *"How old is Harry Potter?"* → "I don't know". The answer is spread across the story and never stated in one sentence the retriever can find.
- **Counts and complete lists.** *"How many student names are mentioned at the Sorting Hat ceremony?"* The correct answer is 25. One configuration said 19 and then listed only 6 names, leaving out Harry, Hermione and Ron. Across the 8 configurations the counts were 1, 4, 5, 7, 19 and 21, and one answer was empty. The model also made up names such as Percy Weasley. Questions about the number of teachers and subjects showed the same pattern: wrong counts and incomplete lists.

### Key takeaway

Top-k retrieval only shows the model 5 chunks, so this architecture **can't give complete, database-style answers** such as "list every X" or "how many Y". We noticed this while thinking about a real use case: a bot that returns *all* jobs requiring SQL or Python from a job list. A task like that needs structured data and a query (SQL or a filter), possibly combined with an LLM, not pure similarity search.

## Project structure

| File | Purpose |
|---|---|
| `01_clean_book_text.ipynb` | Cleans the raw book export (`harry_potter_philosophers_stone_raw.txt` → `harry_potter_philosophers_stone.txt`) |
| `02_build_vector_index.ipynb` | Chunks and embeds the book, then builds and saves the vector index |
| `03_chatbot_app.ipynb` | Loads the index, builds the chat engine and launches the Gradio app. Also holds the test loop |
| `test_results_chatbot_v2.csv` | Test questions, bot answers and expected answers for one configuration |
| `presentation_hp_bot.docx` | Script of our final presentation |
| `requirements.txt` | Python packages |
| `.env.example` | Template for your API keys |

Created locally when you run the notebooks (not in the repo): `harry_potter_philosophers_stone.txt`, `vector_index_all-MiniLM-L6-v2/`, `embedding_model/`.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env    # then add your own Groq and Hugging Face keys
```

A free Groq API key is available at [console.groq.com](https://console.groq.com).

## Usage

1. Get your own copy of the book. The official eBook is published by Pottermore Publishing ([where to buy](https://www.pottermorepublishing.com/publications/9781781100219-1-harry-potter-and-the-philosophers-stone/), ISBN 9781781100219). Export it to plain text and save it in the project folder as `harry_potter_philosophers_stone_raw.txt`.
2. Run `01_clean_book_text.ipynb` to create `harry_potter_philosophers_stone.txt`.
3. Run `02_build_vector_index.ipynb` once to build and save the index.
4. Run `03_chatbot_app.ipynb` and open the Gradio link to chat.

Example questions: *"Who is Harry Potter?"*, *"Which firm does Mr. Dursley work at?"*, *"Where is the Philosopher's Stone hidden?"*

## Practical notes

- **Chunk size:** with larger chunks, the embedding model cut off part of the text. We reduced the chunks to 400 tokens and increased the overlap.
- **Free-tier limits:** Groq rate limits (HTTP 429) mean the automated tests need a pause between questions. Setting `reasoning_effort="low"` saves tokens.

## Note on the data

The book text is copyrighted and is **not** included in this repository. Use your own copy for personal and educational use only.

## Authors

- **Omveer Singh**
- **Tatiana Pashkova** – [GitHub](https://github.com/tatiana-pashkova)

WBS Coding School – Data Science Bootcamp
