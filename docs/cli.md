---
title: CLI Usage
description: "Command-line reference, flags, and UNIX pipe examples for kaptor."
author: Tom Stanton
icon: lucide/terminal
---

```python exec="on" idprefix=""
import re

from kaptor.cli import App

print(re.sub(r"\[(`[^`]+`)\]\[baclib\.[^\]]+\]", r"\1", App.CLI.to_markdown()))
```
