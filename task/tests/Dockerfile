FROM {{base_image}}

{{image_steps}}
RUN npm install -g {{judge_package}}@{{judge_harness_version}}

COPY . /tests/
RUN chmod +x /tests/test.sh && chmod 700 /tests
