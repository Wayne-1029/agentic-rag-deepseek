from agentic_rag_deepseek.agent import run_agent


def main() -> None:
    result = run_agent(
        "为什么 nightly heavy-deploy job 要在 03:47 UTC 运行？",
        verbose=True,
    )
    print("\n=== Search Draft ===")
    print(result.answer)
    print(f"\nRequests: {result.requests}")
    print(f"Tool calls: {len(result.tool_trace)}")
    print(f"Tokens: {result.input_tokens} input / {result.output_tokens} output")


if __name__ == "__main__":
    main()
