"""Prompts and JSON example for sequential plain-LangChain generation."""

SYSTEM = """You are creating an evaluation question from provided book text only.
Return valid JSON matching the requested schema exactly.
Never add information outside the passage(s)."""

EXAMPLE = """Example JSON:
{"skip": false, "skip_reason": "", "question": "What are the main components of an information system?",
"why_both_needed": "", "shared_concept": "",
"reference_answer": "An information system consists of people, data, procedures, hardware, and software.",
"evidence": ["an information system typically consists of five key components - people, data, procedures, hardware, and software."]}"""


def single_prompt(passage, requested_type, existing_questions=None, existing_evidence=None):
    existing_questions = existing_questions or []
    existing_evidence = existing_evidence or []
    distinct_fact = ""
    if existing_questions or existing_evidence:
        distinct_fact = f"""
This passage has already supported these question(s): {existing_questions}
Previously used evidence/facts: {existing_evidence}
Ask ONE question about a different fact. Do not repeat their topic or answer."""
    return f"""{SYSTEM}
Create a {requested_type} question from this ONE passage.
The question must make sense on its own and use normal capitalization and correct spelling.
Write it as a student who has NOT read the text would ask. Name the concept and ask what it is, what its parts are, how or why it relates to something.
Do not quote or closely copy a book definition in the question.
Do not ask a definition-and-ask-for-the-term question such as "What is the term for [definition]?"
Avoid reusing the evidence sentence's wording; keep shared content words below half when possible.
Do not include a topic such as "in health care" unless this passage explicitly ties the facts to that topic; otherwise omit the topic.
Ban phrases: "according to the text", "according to the reference", "according to the passage",
"in the text", "the author", "above", "this chapter", "reference source", "OpenStax",
"LinkedIn", URLs, and questions asking where something can be accessed.
Restore capitals for acronyms and proper nouns, such as IS, CSR, and United Nations.
Do not ask about code, figures, tables, page numbers, footnotes, or running headers and footers.
Prefer definitions, lists, comparisons, causes, or processes clearly explained in the passage.
Write a reference answer in 2 to 3 sentences using only the passage.
Every sentence in the reference answer must be supported by one or more evidence sentences.
Copy up to 3 evidence sentences exactly from the passage; each must be under 30 words.
If the answer has more points than the evidence covers, add evidence for every point or remove unsupported points from the answer.
Set why_both_needed and shared_concept to empty strings for a single-passage question.
If unsuitable, set skip=true and explain briefly.
{f'Require a real why or how question. Set skip=true unless the passage supports a genuine explanation.' if requested_type == 'explain' else 'Use a clear lookup question.'}
{distinct_fact}
{EXAMPLE}

PASSAGE:
{passage}"""


def pair_prompt(passage_a, passage_b, metadata_a, metadata_b):
    return f"""{SYSTEM}
Create a synthesis question that BOTH passages directly address, about one concept that appears in both.
Both passages must be from DIFFERENT chapters.
The question must make sense on its own and use normal capitalization and correct spelling.
Write it as a student who has NOT read either passage would ask, naming the shared concept and asking how it is treated in each chapter or how the ideas connect.
Do not quote or closely copy a definition in the question.
Ban phrases: "according to the passage", "in this text", "the author", "above", "this chapter".
Do not ask about code, figures, tables, page numbers, footnotes, or running headers and footers.
Write a reference answer in 3 to 4 sentences using only the passages.
Copy one evidence sentence from EACH passage exactly; each must be under 30 words.
Every sentence in the answer must be supported by one or more evidence sentences.
Set why_both_needed to exactly one sentence explaining why one passage cannot answer the question.
Set shared_concept to the exact term that appears in both passages and in the question.
Set skip=true if the passages only mention different topics or if one passage alone can answer the question.
{EXAMPLE}

PASSAGE A ({metadata_a}):
{passage_a}

PASSAGE B ({metadata_b}):
{passage_b}"""
