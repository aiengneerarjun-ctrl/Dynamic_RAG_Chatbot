const API = "http://127.0.0.1:8000";

function addMessage(text, type){

    const messages =
        document.getElementById("messages");

    const div =
        document.createElement("div");

    div.classList.add(
        "message",
        type
    );

    div.innerText = text;

    messages.appendChild(div);

    return div;
}


async function sendMessage(){

    const input =
        document.getElementById("messageInput");

    const message = input.value;

    addMessage(message, "user");

    input.value = "";

    const botDiv =
        addMessage("", "bot");

    const response = await fetch(
        `${API}/chat`,
        {
            method:"POST",

            headers:{
                "Content-Type":"application/json"
            },

            body:JSON.stringify({
                message:message
            })
        }
    );

    const data = await response.json();

    let i = 0;

    const text = data.answer;

    const interval = setInterval(()=>{

        botDiv.innerText += text[i];

        i++;

        if(i >= text.length){

            clearInterval(interval);

        }

    },20);
}


async function uploadPDF(){

    const fileInput =
        document.getElementById("pdfInput");

    const file = fileInput.files[0];

    const formData = new FormData();

    formData.append(
        "file",
        file
    );

    await fetch(
        `${API}/upload`,
        {
            method:"POST",
            body:formData
        }
    );

    alert("PDF Uploaded");
}
