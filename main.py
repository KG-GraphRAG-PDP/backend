from fastapi import FastAPI

app = FastAPI(
    title="My FastAPI Project",
    version="1.0.0"
)

@app.get("/")
async def root():
    return {"message": "Hello World!"}