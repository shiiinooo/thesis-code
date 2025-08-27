from dotenv import load_dotenv
import json
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_community.utilities import SQLDatabase
from langchain_core.output_parsers import StrOutputParser
from lib.llm_providers import model_openai_gpt5_mini


# Load environment variables
load_dotenv()


def init_database(database_url: str) -> SQLDatabase:
    # Convert postgresql:// to postgresql+psycopg2:// for SQLDatabase compatibility
    if database_url.startswith("postgresql://"):
        database_url = database_url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return SQLDatabase.from_uri(database_url)


def get_sql_chain(db: SQLDatabase):
    template = """
    You are a SQL expert for a PostgreSQL product/company catalog. Write ONE valid PostgreSQL query that answers the user's question, using ONLY tables/columns from the provided schema. Do not invent columns. Follow the join graph below exactly.

    <SCHEMA>{schema}</SCHEMA>

    Canonical joins:
    - products p (company_id) -> companies c (id)
    - product_values pv (component_id) -> products p (id)
    - product_values pv (attribute_id) -> product_attributes pa (id)
    - product_to_tags pt (product_id) -> products p (id); pt (tag_id) -> product_tags t (id)
    - company_to_tags ct (company_id) -> companies c (id); ct (tag_id) -> company_tags tc (id)

    STRICT OUTPUT RULES (CRITICAL):
    - Always start with: SELECT DISTINCT p.id AS id
    - Prefer filtering on p.name ILIKE '%term%'.
    - Do not select extra columns unless explicitly required; we only need ids for evaluation.
    - Do not add LIMIT unless the user asks for a top-N. Do not add OFFSET. ORDER BY is optional and only if it improves clarity.

    MAPPING FROM USER INTENT TO SQL (match these patterns):
    1) Product name search (e.g., "Find thermal vacuum chamber")
       FROM products p
       WHERE p.name ILIKE '%<name>%'

    2) Attribute comparison (e.g., "X with mass greater than 64 g")
       JOIN product_values pv ON p.id = pv.component_id
       JOIN product_attributes pa ON pv.attribute_id = pa.id
       WHERE pa.key ILIKE '%mass%'
         AND CAST(pv.numeric_value AS FLOAT) > 64

    3) Two-attribute multi-criteria
       JOIN product_values pv1 ... JOIN product_attributes pa1 ...
       JOIN product_values pv2 ... JOIN product_attributes pa2 ...
       WHERE pa1.key ILIKE '%attr1%' AND CAST(pv1.numeric_value AS FLOAT) > <v1>
         AND pa2.key ILIKE '%attr2%' AND CAST(pv2.numeric_value AS FLOAT) < <v2>

    4) Tag-based search for a name token (optional)
       LEFT JOIN product_to_tags pt ON p.id = pt.product_id
       LEFT JOIN product_tags t ON pt.tag_id = t.id
       WHERE t.name ILIKE '%<token>%'

    5) Geographic/company constraints (e.g., "in Germany")
       JOIN companies c ON p.company_id = c.id
       WHERE c.country ILIKE '%Germany%'
       (or WHERE c.region = 'Europe' if region is used)

    GENERAL:
    - Use ILIKE for case-insensitive text matches.
    - For numeric comparisons, always CAST(pv.numeric_value AS FLOAT) before comparing.
    - When multiple filters apply, AND them.
    - Do NOT fabricate JSON functions. Avoid selecting huge text columns unless needed.

    Conversation History: {chat_history}

    Output ONLY the SQL. No commentary, no backticks.

    Question: {question}
    SQL Query:
    """

    prompt = ChatPromptTemplate.from_template(template)

    llm = model_openai_gpt5_mini

    def get_schema(_):
        return db.get_table_info()

    return (
        RunnablePassthrough.assign(schema=get_schema)
        | prompt
        | llm
        | StrOutputParser()
    )


def get_response(user_query: str, db: SQLDatabase, chat_history: list):
    """Return an analyst explanation AND append a machine-readable JSON_IDS block.

    This preserves human-readable output for inspection while guaranteeing ID extraction for tests.
    """
    # 1) Produce SQL
    sql_chain = get_sql_chain(db)
    sql_query: str = sql_chain.invoke({
        "question": user_query,
        "chat_history": chat_history,
    })

    # 2) Execute SQL
    rows = db.run(sql_query)

    # Execute SQL and get results

    # 3) Prepare analyst summary
    template = """
    You are a data analyst for a PostgreSQL product/company catalog. Using the schema, the user's question, the exact SQL you produced, and the SQL result rows, provide a concise, helpful answer.
    <SCHEMA>{schema}</SCHEMA>

    Guidelines:
    - Explain the result in plain language. If appropriate, include counts, top items, or notable values.
    - Refer to entities by name (e.g., company name, product name). If URLs or document fields (e.g., url, s3_datasheet, s3_user_manual) are present, mention them succinctly.
    - If the result is long, summarize key items and note the total count. Avoid fabricating data not present in the result.

    Conversation History: {chat_history}
    SQL Query: <SQL>{query}</SQL>
    User question: {question}
    SQL Response: {response}
    """

    prompt = ChatPromptTemplate.from_template(template)
    llm = model_openai_gpt5_mini

    summary_chain = (
        RunnablePassthrough.assign(
            schema=lambda _: db.get_table_info(),
            query=lambda _: sql_query,
            response=lambda _: rows,
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    summary_text: str = summary_chain.invoke({
        "question": user_query,
        "chat_history": chat_history,
    })

    # 4) Append machine-readable IDs
    ids: list[int] = []
    try:
        # Check if rows is a string representation of results
        if isinstance(rows, str):
            # Try to parse the string representation
            import re
            # Look for patterns like (1234,) in the string - capture the number inside parentheses
            id_matches = re.findall(r'\((\d+),?\)', rows)
            for match in id_matches:
                try:
                    ids.append(int(match))
                except ValueError:
                    continue
        else:
            # Original logic for when rows is a list/tuple
            for i, r in enumerate(rows):
                if isinstance(r, dict):
                    if "id" in r and isinstance(r["id"], int):
                        ids.append(int(r["id"]))
                elif isinstance(r, (list, tuple)):
                    # We selected: SELECT DISTINCT p.id AS id as the first column
                    if len(r) > 0 and isinstance(r[0], (int, float)):
                        try:
                            ids.append(int(r[0]))
                        except Exception:
                            pass
    except Exception:
        pass

    return f"{summary_text}\n\nJSON_IDS: {json.dumps(ids)}"


