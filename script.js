async function startCamera() {
  const video = document.getElementById("video");
  const overlay = document.getElementById("overlay");

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: true,
      audio: false
    });

    video.srcObject = stream;
    video.style.display = "block";
    overlay.style.display = "none";

  } catch (error) {
    alert("⚠️ Camera permission denied or not working");
    console.error(error);
  }
}