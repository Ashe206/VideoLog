import sqlite3
import re
from reasoning.prompts import SQL_SYSTEM_PROMPT


def extract_and_validate_sql(llm_output: str) -> str:
    """
    Cleans markdown formatting and enforces strict read-only SELECT validation
    to prevent prompt-injection attacks on the local database.
    """
    sql_match = re.search(r"```sql\s*(.*?)\s*```", llm_output, re.DOTALL | re.IGNORECASE)
    query = sql_match.group(1).strip() if sql_match else llm_output.strip()

    clean_query = query.upper().replace("\n", " ").strip()

    if not clean_query.startswith("SELECT"):
        raise PermissionError("Security Guardrail: Only SELECT statements are permitted.")

    blacklisted_keywords = ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "REPLACE", ";", "ATTACH"]
    for keyword in blacklisted_keywords:
        if re.search(r'\b' + keyword + r'\b', clean_query):
            raise PermissionError(f"Security Guardrail: Prohibited destructive keyword detected: '{keyword}'")

    return query

def execute_sql_query(db_path: str, raw_query: str, video_id: int) -> list:
    """
    Executes a validated read-only SQL string using explicit parameterized
    dictionary variables to shield the local system environment.
    """
    safe_query = extract_and_validate_sql(raw_query)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    try:
        cur.execute(safe_query, {"current_video_id": video_id})
        rows = cur.fetchall()
        result = [dict(row) for row in rows]
        return result
    except Exception as e:
        return [f"Database Execution Error: {str(e)}"]
    finally:
        conn.close()

def run_agent_loop(client, model_name: str, db_path: str, video_id: int, user_question: str) -> dict:
    """
    Orchestrates the Text-to-SQL loop:
    1. Generates SQL from user prompt
    2. Validates and executes SQL against SQLite
    3. Feeds raw data back to LLM for a natural language conclusion
    """
    print(f"Generating SQL for video_id={video_id}...")

    messages = [
        {"role": "system", "content": SQL_SYSTEM_PROMPT},
        {"role": "user", "content": f"Context: Current Target Video ID is {video_id}.\nQuestion: {user_question}"}
    ]

    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0.0
    )

    raw_llm_output = response.choices[0].message.content

    try:
        validated_sql = extract_and_validate_sql(raw_llm_output)
        print(f"Executing SQL: {validated_sql}")

        db_results = execute_sql_query(db_path, validated_sql, video_id)
        print(f"DB rows returned: {db_results}")

    except Exception as security_error:
        print(f"Security interception: {str(security_error)}")
        return {
            "sql": "BLOCKED",
            "answer": f"I couldn't complete this query safely. {str(security_error)}"
        }

    synthesis_prompt = f"""
    You are VideoLog's analytics reporter. Translate the raw SQL database results into a natural, conversational response answering the user's question.

    User Question: {user_question}
    Executed SQL: {validated_sql}
    Database Result: {db_results}

    Guidelines:
    - Base your response entirely on the factual database results provided.
    - If the database result is empty or 0, state that clearly (e.g., 'No people were detected').
    - Do not make up or extrapolate tracking events.
    """

    synthesis_response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": synthesis_prompt}],
        temperature=0.3
    )

    return {
        "sql": validated_sql,
        "answer": synthesis_response.choices[0].message.content
    }