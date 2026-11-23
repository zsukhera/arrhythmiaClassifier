import sys, wfdb
db = sys.argv[1]
out = '/home/i230510/Desktop/arrhythmiaClassifier/datasets/external/' + db
wfdb.dl_database(db, dl_dir=out, annotators=['atr'], overwrite=False)
recs = wfdb.get_record_list(db)
open(out + '/RECORDS', 'w').write('\n'.join(recs) + '\n')
print('done', db, len(recs))
