# syntax=docker/dockerfile:1
FROM python:3.13-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -r /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
# dsv-wrapper (iExam + Daisy exam transfers) comes from its repository.
ARG DSV_WRAPPER_REF=master
RUN pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir \
      "dsv-wrapper @ git+https://github.com/Edwinexd/dsv-wrapper@${DSV_WRAPPER_REF}"
COPY server.py ./

# uid 1000 matches the host owner of the bind-mounted data dir, so fetched
# reports and scans land in exams_in_raw/ and scans/ with the right owner.
RUN adduser --disabled-password --gecos "" --uid 1000 app
USER app

ENV TENTANATOR_DATA_DIR=/data
EXPOSE 8010
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8010"]
