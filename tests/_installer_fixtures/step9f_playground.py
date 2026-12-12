"""Apply verified integration anchors without replacing unrelated source files."""
import argparse
import os
from pathlib import Path
import shutil

OLD_LABEL = '["Fine-tuning SAN"] if san_demo_enabled else []'
NEW_LABEL = '["Fine-tuning"] if san_demo_enabled else []'
OLD = '''            from experiments.san_qlora.demo import render as render_san_demo
        except ModuleNotFoundError:
            st.info("Module de démonstration SAN non installé.")
        else:
            render_san_demo(user, connect)'''
NEW = '''            from experiments.san_qlora.playground import render as render_finetuning
        except ModuleNotFoundError:
            st.info("Laboratoire fine-tuning non installé.")
        else:
            render_finetuning(user, connect)'''
OLD_DOC = '# Local SAN fine-tuning demonstration'
DOC_NOTE = '\n\n> Historical V1 import instructions. The current V1/V2 playground setup and access controls are documented in `STEP_9F_PLAYGROUND.md` at the repository root.'


def patch(text):
    if text.count(NEW)==1 and text.count(NEW_LABEL)==1 and OLD not in text and OLD_LABEL not in text:
        return text
    if text.count(OLD)!=1 or text.count(OLD_LABEL)!=1 or NEW in text or NEW_LABEL in text:
        raise ValueError('app.py integration anchors differ. No changes made.')
    updated = text.replace(OLD,NEW,1).replace(OLD_LABEL,NEW_LABEL,1)
    compile(updated,'app.py','exec')
    return updated


def patch_tab_test(text):
    # Preserve the existing test cases and assertions, changing only the three
    # expected labels to reflect the actual UI rename.
    old, new = "'Fine-tuning SAN'", "'Fine-tuning'"
    if text.count(old)==0 and text.count(new)==3:
        return text
    if text.count(old)!=3 or text.count(new)!=0:
        raise ValueError('Existing tab-label test differs. No changes made.')
    updated=text.replace(old,new)
    compile(updated,'tests/test_step8b_mlflow_ui.py','exec')
    return updated


def patch_doc(text):
    if OLD_DOC+DOC_NOTE in text:
        return text
    if text.count(OLD_DOC)!=1:
        raise ValueError('Existing V1 documentation differs. No changes made.')
    return text.replace(OLD_DOC,OLD_DOC+DOC_NOTE,1)


def transform(original,fn):
    text=original.decode('utf-8-sig').replace('\r\n','\n')
    updated=fn(text)
    if updated==text:
        return original
    newline='\r\n' if b'\r\n' in original else '\n'
    prefix=b'\xef\xbb\xbf' if original.startswith(b'\xef\xbb\xbf') else b''
    return prefix+updated.replace('\n',newline).encode('utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    if not (root/'app.py').is_file() or not (root/'experiments/san_qlora/playground.py').is_file():
        raise SystemExit('Extract the ZIP into the existing MantiClone repository root first.')
    changes=[]
    try:
        for rel,fn in [('app.py',patch),('tests/test_step8b_mlflow_ui.py',patch_tab_test),('experiments/san_qlora/LOCAL_DEMO.md',patch_doc)]:
            file=root/rel
            original=file.read_bytes()
            updated=transform(original,fn)
            if updated!=original:
                backup=root/'data'/'step9f_playground_backup'/rel
                if backup.exists() and backup.read_bytes()!=original:
                    raise ValueError('Existing backup differs: '+rel)
                changes.append((file,original,updated,backup))
    except (OSError,ValueError,SyntaxError) as e:
        raise SystemExit(str(e))
    if not changes:
        print('Already installed.'); return
    if args.dry_run:
        for file,*_ in changes: print('Verified:',file.relative_to(root))
        print('No files changed.'); return
    for file,original,updated,backup in changes:
        backup.parent.mkdir(parents=True,exist_ok=True)
        if not backup.exists(): shutil.copy2(file,backup)
    written=[]
    try:
        for file,original,updated,backup in changes:
            temp=file.with_name(file.name+'.step9f.tmp')
            try:
                temp.write_bytes(updated)
                os.replace(temp,file)
                written.append((file,original))
            finally:
                temp.unlink(missing_ok=True)
    except OSError:
        for file,original in reversed(written): file.write_bytes(original)
        raise
    print('Installed fine-tuning playground. Backup: data/step9f_playground_backup/')

if __name__=='__main__': main()
