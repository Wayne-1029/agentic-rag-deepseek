from agentic_rag_deepseek.tools import grep, list_files, read_file


def main() -> None:
    print("Files:")
    for path in list_files():
        print(f"- {path}")

    print("\nSearch results:")
    for hit in grep("03:47 UTC"):
        print(hit)

    print("\nExcerpt:")
    print(read_file("07-data-pipeline-docs.md", offset=20, limit=20))


if __name__ == "__main__":
    main()
