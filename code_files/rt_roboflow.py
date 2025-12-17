from roboflow import Roboflow

rf = Roboflow(api_key="paper-cups-einhd/2")
project = rf.workspace().project("Paper Cups")
model = project.version("paper-cups-einhd/2").model

job_id, signed_url, expire_time = model.predict_video(
    "football-video.mp4",
    fps=5,
    prediction_type="batch-video",
)

results = model.poll_until_video_results(job_id)

print(results)