"""Unmodified locked analysis, with a file enumeration correction. Original failure in runs/stats.log."""
import effects,confirm_stats
from util import *
def all_parts(folder):
 folder=Path(folder)
 data=[z for f in sorted(folder.glob('[0-9][0-9][0-9][0-9].json')) for z in read(f)['rows']]
 cfg=read(folder/'config.json')
 assert len(data)==cfg.get('nrows',cfg.get('n'))
 return data
if __name__=='__main__':
 freeze('locks/read_fix.json',dict(code=codes('read_all'),original=sha('locks/confirm.json'),reason='Reader missed chunk 1056 in two free continuation directories. Include all four digit batch names.'))
 effects.raw=all_parts
 confirm_stats.main()

