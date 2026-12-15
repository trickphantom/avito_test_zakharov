основной файл с решением переименован в solve.py. 
для запуска распакуйте решение и через терминал зайдите в папку с файлом solve.py
скопируйте файлы с данными (test.csv.gz; train.csv.gz; sample_submission.csv) в папку data рядом с pack_submission.py, оставьте файлы сжатыми
установите небходимые библиотеки через requirements.txt (команда в терминал: python -m pip install -r requirements.txt)
далее в терминал команда: python solve.py --data data --output result
на случай если у вас данные лежат в другой папке, путь к ней можете прописать вместо data в команде терминала 
(python solve.py --data 'ваш путь' --output result)
после выполнения скрипта должна появиться папка result с двумя файлами .csv (полное решение и топ 10)

