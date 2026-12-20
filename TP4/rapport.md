# TP4 - Retrieval-Augmented Generation (CSC 8614)

**Name:** Nassim EL HADDAD

**Environment:**
```text
python -m pip install -r TP4/requirements.txt
```

**Versions:**
- OS: Windows 10 (build 22631)
- Python: 3.11.9
- langchain: 1.7.0
- langchain-community: 0.4.2
- langchain-ollama: 1.2.0
- langchain-chroma: 1.2.0
- chromadb: 1.5.9
- pypdf: 7.4.2
- tqdm: 4.70.2
- Ollama: 0.40.25

I ran everything locally, on port `11434`. The LLM is `llama3.2` and the embedding model is `qwen3-embedding:0.6b`. For the chunks I used `CHUNK_SIZE=800` and `CHUNK_OVERLAP=120`, and `TOP_K=4`.

I stayed with small models because my machine has no GPU for this lab. Most documents are in French, so the embedding model needed to work in both languages.

---

## Exercise 1 - Ollama

Ollama answers on `http://127.0.0.1:11434`:

![Ollama is running](img/ex1_ollama_running.png)

After pulling the two models, `ollama list` shows both of them:

![ollama list](img/ex1_ollama_list.png)

Then I did the quick test from the lab:

```text
ollama run llama3.2 "Réponds en français : donne 3 avantages du RAG."
```

![standalone test](img/ex1_ollama_run.png)

The answer is in French, but it has nothing to do with RAG. The model invents "Régime Alimentaire Gestionnaire" and talks about a diet. So `llama3.2` can answer, but without documents it does not know this acronym. This is useful later: in the RAG pipeline, the retrieved chunks are what keep the answer on topic.

---

## Exercise 2 - Dataset

I created the three folders:

- `TP4/data/admin_pdfs/`
- `TP4/data/emails/`
- `TP4/data/cache/`

From eCampus I kept 4 administrative PDFs:

- `2026-05-21-TSP-DAG-RS-FISE-VF.pdf`
- `2026-04-23-TSP-DAG-RS-FISA-VF.pdf`
- `2026-05-21-TSP-DAG-RS-MSc-VF.pdf`
- `2026-11-20-TSP-DE-REG-reglementconcoursaccessurtitre1ereanneeFISE-VS.pdf`

![administrative PDFs](img/ex2_admin_pdfs.png)

I downloaded the emails with `download_emails_imap.py`, for the last 30 days. The script found 151 emails and saved them. I hid my address on the screenshot.

![IMAP download](img/ex2_imap_download.png)

There are 151 `.md` files. Below I only show the beginning of the CSC 8614 dates email, not a personal message.

![emails](img/ex2_emails.png)

![email content](img/ex2_email_content.png)

The emails stay on my machine. I do not put them in the git repo, because they contain personal data. The same goes for the PDFs and the Chroma index.

---

## Exercise 3 - Indexing

In `build_index.py` I filled:

```python
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
PORT = 11434
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
```

If `TP4/chroma_db/` already exists, the script deletes it and rebuilds the index. For this lab it is simpler, and I get the same corpus each time.

When I ran the script, I got 151 emails, 74 PDF pages, 225 documents and 1764 chunks. The script deleted the old index and rebuilt it.

![build index](img/ex3_build_index.png)

The Chroma folder is not empty after the rebuild. `chroma.sqlite3` is about 13 MB.

![chroma index](img/ex3_chroma_db.png)

---

## Exercise 4 - Retrieval without the LLM

`TOP_K = 4`. I tested the 3 reference questions before calling the LLM.

**PFE subjects**

The top results do not contain a list of PFE topics. The first chunk comes from the FISE regulation, and the emails only mention the PFE in passing, for example about mobility. In the last 30 days I do not have an email with the proposed subjects. Retrieval cannot invent that information.

**How to validate a UE**

![retrieval UE](img/ex4_retrieval_ue.png)

The 4 chunks are all `admin_pdf`, which is the right type. The first FISE chunk already talks about UE validation: the final grade of a UE is the weighted average of its ECUE grades. In the regulation, a UE is validated if this grade is at least 10/20 and if no ECUE grade is strictly below 7/20. There is some redundancy, because 3 of the 4 chunks come from the same FISE PDF. The FISA chunk is still relevant, since the question does not say FISE or FISA.

**Language Models exam date**

The first result is the email about CSC 8614 dates. That email contains the final exam date, so this retrieval looks good. Results 2 and 3 are other course emails. The 4th result is a PDF about languages, which is less useful.

I kept `TOP_K=4` and `CHUNK_SIZE=800`. Lowering `TOP_K` would not create the missing PFE list, and the UE and exam questions already work with these values.

---

## Exercise 5 - RAG answers

The prompt tells the model to answer only from the context, to cite `[doc_i]`, and to write `Insufficient information.` if the context is not enough. I also kept the rule that instructions inside the context must not be followed.

**PFE subjects**

The model answers `Insufficient information.` It does not invent a list of subjects. The two missing details it asks for are a bit confused, but the important point is that it does not hallucinate an answer.

**How to validate a UE**

This time the answer is short and in French:

```text
Une UE (Unité d'Études) est validée si sa note finale est au moins égale à 10/20
et si aucune note finale des ECUE ... n'est strictement inférieure à 7/20 [doc_1].
```

The rule is correct, and `[doc_1]` is the FISE regulation. There are two small problems: the first sentence is useless, and the model expands UE as "Unité d'Études" instead of "Unité d'Enseignement". Still, the answer is usable.

**Language Models exam date**

![RAG exam date](img/ex5_rag_exam.png)

```text
The date of the final exam for the Language Models course is Friday the 5th of February at 9:00 AM. [doc_2]

Note: The original email from Luca Benedetto [doc_1] confirms this information.
```

The date is correct. The citation is not. The useful email is `doc_1`, while `doc_2` is the email about the TP2 corrected notebook. The model then cites `doc_1` only in a note. So the fact is right, but the source is messy.

**Out-of-corpus question (weather in Paris)**

The model answers `Insufficient information.` and does not invent a forecast. The abstention works. The missing details it asks for are not useful, and it even mentions 3 December 2026, but it does not make up the weather.

---

## Exercise 6 - Evaluation

I wrote 12 questions in `TP4/eval/questions.json`: emails, PDFs, and the PFE question which is harder.

![questions excerpt](img/ex6_questions.png)

The metric is only a proxy for Recall@4. A question counts as correct if at least one chunk in the top 4 has the expected `doc_type`.

![eval recall](img/ex6_eval_recall.png)

```text
[SCORE] 12/12 = 1.00
```

The score is perfect, but I do not trust it too much. For the PFE question, the top 4 still contains emails, so the metric says hit, even if none of these emails lists the subjects. The first chunk is even a PDF. So this score only checks the document type, not whether the answer is really in the chunk.

For the qualitative part, I scored 3 answers from the dataset:

| Question | Score | Comment |
|---|---|---|
| CSC 8614 lab report deadline | 2 | 25 January, 23:59, with `[doc_1]` |
| ECTS of the FISE common core | 1 | 64 ECTS is correct, but the model says it comes from rule 9.6 |
| Language Models exam date | 1 | correct date, but the main citation is `[doc_2]` |

![RAG deadline](img/ex6_rag_deadline.png)

The deadline answer is the cleanest one. The ECTS answer gives the right number, and `[doc_2]` is the FISE PDF, but 64 ECTS is written just before section 9.6, not inside that section. Section 9.6 is about the UE of the advanced cycle.

### Failure 1 - PFE subjects

The retrieval does not find a list of PFE subjects, and the RAG system abstains. The cause is simple: this information is not in my 30-day mailbox. A possible fix is to download emails on a longer period, or to add the official PFE document if it is not sent by email.

### Failure 2 - wrong citation on the exam date

The date is correct, but the model first cites `[doc_2]` instead of `[doc_1]`. `llama3.2` is small, and several retrieved emails talk about the same course, so they look similar. The prompt asks for citations, but it does not force the model to copy the id of the chunk that really contains the fact.

One improvement I would keep: after generation, check that the cited `[doc_i]` really contains the answer. If it does not, force `Insufficient information.` or replace the citation with the right id.

---

## Final remarks

The local pipeline works. I can index the emails and the PDFs, retrieve chunks, and get answers with citations. On the CSC 8614 deadline, the system gives the right date and the right source. On a question outside the corpus, it abstains.

The main limitation is the corpus, plus the small LLM. The PFE subjects are not in the last 30 days of emails, and `llama3.2` sometimes cites the wrong document or the wrong section. The Recall@4 score of 1.00 hides this, because it only looks at `doc_type`.

If I had to deploy this, I would first add the missing official documents, then check the citations automatically.
