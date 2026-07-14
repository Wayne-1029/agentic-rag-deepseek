from agentic_rag_deepseek.agent import run_verified_agent


def main() -> None:
    result = run_verified_agent(
        "为什么 nightly heavy-deploy job 要在 03:47 UTC 运行？",
        verbose=True,
    )

    print("\n=== Final Answer ===")
    print(result.answer)

    print("\n=== Verified Citations ===")
    if not result.citations:
        print("没有引用。")
    for citation in result.citations:
        print(f"- {citation.file}:{citation.line_start}-{citation.line_end}")
        print(citation.quote)

    print("\n=== Run Summary ===")
    print(f"API requests: {result.requests}")
    print(f"Tool calls: {len(result.tool_trace)}")
    print(f"Input tokens: {result.input_tokens}")
    print(f"Output tokens: {result.output_tokens}")
    print(f"Citation repairs: {result.repair_attempts}")
    print(f"Evidence sufficient: {result.output.evidence_sufficient}")


if __name__ == "__main__":
    main()
