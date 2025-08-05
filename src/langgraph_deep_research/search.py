from ddgs import DDGS


def search(query: str):
    with DDGS() as ddgs:
        results = ddgs.text(query, max_results=10)
        formatted_results = [
            {"url": res.get("href", ""), "content": res.get("body", "") + "\n"}
            for res in results
        ]
        return formatted_results


if __name__ == "__main__":
    print(search("capital of France"))
