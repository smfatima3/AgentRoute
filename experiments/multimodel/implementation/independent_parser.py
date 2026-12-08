import re
def final(text):
    found=re.findall(r'^\s*(?:FINAL(?: ANSWER)?|ANSWER)\s*:\s*(.*?)\s*$',text,re.I|re.M)
    s=found[-1] if found else (text.strip() if '\n' not in text.strip() else '')
    m=re.fullmatch(r'\(?([A-D])\)?[.]?',s.strip(),re.I)
    return m[1].upper() if m else None
