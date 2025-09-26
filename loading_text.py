import requests

url = "https://www.gutenberg.org/files/76926/76926-0.txt"

response = requests.get(url)
if response.status_code == 200:
    text = response.text
    with open("florentine.txt", "w", encoding="utf-8") as f:
        f.write(text)
    print("Book downloaded and saved as florentine.txt")
else:
    raise RuntimeError(f"Failed to download book. Status code: {response.status_code}")
