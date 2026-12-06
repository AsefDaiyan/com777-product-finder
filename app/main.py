from fastapi import FastAPI

app = FastAPI(title="Independent Grocer Product Finder")


@app.get("/health")
def health():
    return {"status": "ok"}
