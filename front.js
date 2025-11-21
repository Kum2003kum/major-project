async function getChatbotAnswer(question) {
    // Note: The port 5000 must be accessible by your frontend application
    const apiUrl = 'http://127.0.0.1:5000/query'; 
    
    const response = await fetch(apiUrl, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({
            question: question // The question you want to send
        })
    });

    if (response.ok) {
        const data = await response.json();
        return data.answer; // The final answer text
    } else {
        // Handle API errors here
        console.error("Chatbot API Error:", response.status);
        return "Sorry, the chatbot service is currently unavailable.";
    }
}