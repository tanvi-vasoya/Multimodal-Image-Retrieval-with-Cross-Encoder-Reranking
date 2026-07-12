import modal
import subprocess

app = modal.App("download-dataset")

volume = modal.Volume.from_name("abo-images", create_if_missing=True)

image = (
    modal.Image.debian_slim()
    .apt_install("wget", "tar")
)

@app.function(
    image=image,
    volumes={"/vol": volume},
    timeout=60 * 60,  # 1 hour
)
def download_dataset():
    url = "https://amazon-berkeley-objects.s3.amazonaws.com/archives/abo-images-small.tar"

    subprocess.run(
        ["wget", "-O", "/vol/images.tar", url],
        check=True,
    )

    subprocess.run(
        ["tar", "-xf", "/vol/images.tar", "-C", "/vol"],
        check=True,
    )

    volume.commit()

@app.local_entrypoint()
def main():
    download_dataset.remote()