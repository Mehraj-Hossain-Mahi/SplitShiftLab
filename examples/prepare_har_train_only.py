"""Reconstruct only the training CSV using the project's recorded hashes.
Usage: python prepare_har.py /path/to/har.zip /path/to/project /path/to/train.csv
Source https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip
"""
import sys, hashlib, io, json, zipfile, importlib.util
from pathlib import Path
archive,root,output=map(Path,sys.argv[1:])
meta=json.loads((root/'reproducibility/dataset_provenance.json').read_text(encoding='utf-8-sig'))
def sha(b): return hashlib.sha256(b).hexdigest()
from tempfile import TemporaryDirectory
with TemporaryDirectory() as folder, zipfile.ZipFile(archive) as outer:
    with zipfile.ZipFile(io.BytesIO(outer.read('UCI HAR Dataset.zip'))) as z:
        for name in ('X_train.txt','y_train.txt','subject_train.txt'):
            rel='UCI HAR Dataset/train/'+name
            b=z.read(rel)
            print(name,sha(b))
            if sha(b)!=meta['original_source_sha256']['data/uci_har/'+rel]:
                raise ValueError('Source hash mismatch')
            p=Path(folder)/rel
            p.parent.mkdir(exist_ok=True,parents=True)
            p.write_bytes(b)
        sp=importlib.util.spec_from_file_location("prep",root/'examples/prepare_uci_har.py')
        mod=importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
        mod.DATA=Path(folder)/'UCI HAR Dataset'
        df=mod.load_partition('train')
        for eol in ['\r\n','\n']:
            data=df.to_csv(index=False,lineterminator=eol).encode('utf8')
            print('SHA256',sha(data))
            if sha(data)==meta['uci_har']['development_csv_sha256']:
                output.write_bytes(data)
                print('Training file verified',df.shape)
                break
        else: raise ValueError('No matching CSV')
