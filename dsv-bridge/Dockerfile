# syntax=docker/dockerfile:1
FROM python:3.13-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -r /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# dsv-wrapper (iExam + Daisy exam transfers) at the latest commit of its
# default branch on GitHub. ADD re-downloads that commit on every build: while
# it is unchanged the install below stays cached; a new commit busts the cache.
# The exact commit read from it is installed, so the image always matches it.
ADD https://api.github.com/repos/Edwinexd/dsv-wrapper/commits/HEAD /tmp/dsv-wrapper-head.json
RUN sha=$(python -c "import json; print(json.load(open('/tmp/dsv-wrapper-head.json'))['sha'])") \
 && pip install --no-cache-dir "dsv-wrapper @ git+https://github.com/Edwinexd/dsv-wrapper@${sha}" \
 && echo "$sha" > /app/dsv-wrapper.sha
COPY server.py ./

# uid 1000 matches the host owner of the bind-mounted data dir, so fetched
# reports and scans land in exams_in_raw/ and scans/ with the right owner.
RUN adduser --disabled-password --gecos "" --uid 1000 app
USER app

ENV TENTANATOR_DATA_DIR=/data
EXPOSE 8010
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8010"]
