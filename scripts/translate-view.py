# Prints a lesson without its exercise code, which is what a translator needs:
#   python3 scripts/translate-view.py content/02-supervised/01-linear-regression.md
import re, sys
for path in sys.argv[1:]:
    s = open(path).read()
    def ex(m):
        body = m.group(3)
        tests = re.search(r'~~~python tests\n([\s\S]*?)^~~~', body, re.M)
        docs = re.findall(r'def test_\w+\([^)]*\):\s*\n\s*"""([\s\S]*?)"""', tests.group(1)) if tests else []
        names = re.findall(r'def (test_\w+)', tests.group(1)) if tests else []
        if len(docs) != len(names): docs = [d for d in docs] + ['(no docstring) ' + n for n in names[len(docs):]]
        prompt = re.sub(r'^~~~python \w+\n[\s\S]*?^~~~\s*$', '', body, flags=re.M)
        prompt = re.sub(r'\n{3,}', '\n\n', prompt)
        return f"<!-- exercise: {m.group(1)} | {m.group(2)} -->{prompt.rstrip()}\nCHECKS:\n" + "\n".join(docs) + "\n<!-- /exercise -->"
    s = re.sub(r'<!--\s*exercise:\s*([\w-]+)\s*\|\s*(.+?)\s*-->([\s\S]*?)<!--\s*/exercise\s*-->', ex, s)
    print(f"===== {path}\n{s}")
