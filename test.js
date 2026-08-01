fetch("http://localhost:8000/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query: "question according to the context" })
})
.then(res => res.json())
.then(data => console.log(data));
