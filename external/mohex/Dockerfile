# MoHex 2.0 + solvers (benzene), pinned commit. See README.md.
FROM ubuntu:18.04@sha256:152dc042452c496007f07ca9127571cb9c29697f42acbfad72324b2bb2e43c98 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
      git ca-certificates g++ cmake make libdb-dev \
      libboost-dev libboost-thread-dev libboost-system-dev \
      libboost-filesystem-dev libboost-program-options-dev \
      libboost-date-time-dev libboost-test-dev \
 && rm -rf /var/lib/apt/lists/*
ARG COMMIT=95614769bafc9850a3cc54974660bb1795db6086
RUN git clone https://github.com/cgao3/benzene-vanilla-cmake /opt/benzene \
 && cd /opt/benzene && git checkout "$COMMIT" && rm -rf .git
WORKDIR /opt/benzene/build
RUN cmake -DCMAKE_BUILD_TYPE=Release .. && make -j8 mohex wolve

FROM ubuntu:18.04@sha256:152dc042452c496007f07ca9127571cb9c29697f42acbfad72324b2bb2e43c98
RUN apt-get update && apt-get install -y --no-install-recommends \
      libdb5.3++ libdb5.3 \
      libboost-thread1.65.1 libboost-system1.65.1 \
      libboost-filesystem1.65.1 libboost-program-options1.65.1 \
      libboost-date-time1.65.1 \
 && rm -rf /var/lib/apt/lists/*
# The binaries look for pattern files in the path fixed at compile time.
COPY --from=build /opt/benzene/share /opt/benzene/share
COPY --from=build /opt/benzene/build/src/mohex/mohex /usr/local/bin/mohex
COPY --from=build /opt/benzene/build/src/wolve/wolve /usr/local/bin/wolve
WORKDIR /work
ENTRYPOINT ["mohex"]
