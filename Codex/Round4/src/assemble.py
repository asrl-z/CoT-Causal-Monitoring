from pathlib import Path
p=Path('reports')
files=['overview','primary','evidence','policy','native','shortcut','transfer','decision']
report='\n\n'.join((p/(f+'.md')).read_text(encoding='utf-8-sig').strip() for f in files)+'\n'
assert report.count('\n## ')==10 and report.count('\n# ')==0
(p/'FINDINGS.md').write_text(report,encoding='utf8')
print(len(report),'characters')
