## cum rulam?

- avem uvicorn pentru comunicarea cu api-ul
- folosim atat feed-uri rss cat si newsapi (api gratuit cu limita pentru stiri mai vechi)
- `uvicorn src.main:app --reload`
- accesam `http://localhost:8000/doc` unde putem face cereri la api
- baza de date qdrant container in docker
