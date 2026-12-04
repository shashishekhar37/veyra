{{/* Chart name */}}
{{- define "veyra.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/* Fully qualified app name */}}
{{- define "veyra.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{- define "veyra.labels" -}}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" }}
{{ include "veyra.selectorLabels" . }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{- define "veyra.selectorLabels" -}}
app.kubernetes.io/name: {{ include "veyra.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{- define "veyra.serviceAccountName" -}}
{{- if .Values.serviceAccount.create }}
{{- default (include "veyra.fullname" .) .Values.serviceAccount.name }}
{{- else }}
{{- default "default" .Values.serviceAccount.name }}
{{- end }}
{{- end }}

{{- define "veyra.image" -}}
{{ .Values.image.repository }}:{{ .Values.image.tag | default .Chart.AppVersion }}
{{- end }}

{{/* Settings shared by the API pods and the seed Job */}}
{{- define "veyra.storeEnv" -}}
{{- if and (not .Values.redis.url) (not .Values.redis.existingSecret) }}
{{- fail "Set redis.url or redis.existingSecret" }}
{{- end }}
{{- if not .Values.qdrant.url }}
{{- fail "Set qdrant.url" }}
{{- end }}
- name: VEYRA_USE_LOCAL_STORES
  value: "false"
- name: VEYRA_ARTIFACTS_DIR
  value: {{ .Values.artifacts.path | quote }}
{{- if .Values.redis.existingSecret }}
- name: VEYRA_REDIS_URL
  valueFrom:
    secretKeyRef:
      name: {{ .Values.redis.existingSecret }}
      key: {{ .Values.redis.existingSecretKey }}
{{- else }}
- name: VEYRA_REDIS_URL
  value: {{ .Values.redis.url | quote }}
{{- end }}
- name: VEYRA_QDRANT_URL
  value: {{ .Values.qdrant.url | quote }}
- name: VEYRA_QDRANT_COLLECTION
  value: {{ .Values.qdrant.collection | quote }}
- name: VEYRA_QDRANT_COLLECTION_VERSIONED
  value: {{ .Values.qdrant.versionedCollections | quote }}
{{- range $key, $value := .Values.config }}
- name: {{ $key }}
  value: {{ $value | quote }}
{{- end }}
{{- with .Values.extraEnv }}
{{ toYaml . }}
{{- end }}
{{- end }}

{{/* Volumes holding the artifacts (plus a writable /tmp for a read-only root filesystem) */}}
{{- define "veyra.volumes" -}}
- name: tmp
  emptyDir: {}
{{- if eq .Values.artifacts.source "volume" }}
{{- if not .Values.artifacts.volume.claimName }}
{{- fail "artifacts.source=volume needs artifacts.volume.claimName" }}
{{- end }}
- name: artifacts
  persistentVolumeClaim:
    claimName: {{ .Values.artifacts.volume.claimName }}
    readOnly: true
{{- else if eq .Values.artifacts.source "initContainer" }}
- name: artifacts
  emptyDir:
    sizeLimit: {{ .Values.artifacts.initContainer.sizeLimit }}
{{- else if ne .Values.artifacts.source "image" }}
{{- fail "artifacts.source must be one of: image, volume, initContainer" }}
{{- end }}
{{- end }}

{{- define "veyra.volumeMounts" -}}
- name: tmp
  mountPath: /tmp
{{- if eq .Values.artifacts.source "volume" }}
- name: artifacts
  mountPath: {{ .Values.artifacts.path }}
  readOnly: true
  {{- with .Values.artifacts.volume.subPath }}
  subPath: {{ . }}
  {{- end }}
{{- else if eq .Values.artifacts.source "initContainer" }}
- name: artifacts
  mountPath: {{ .Values.artifacts.path }}
  readOnly: true
{{- end }}
{{- end }}

{{- define "veyra.initContainers" -}}
{{- if eq .Values.artifacts.source "initContainer" }}
- name: fetch-artifacts
  image: {{ .Values.artifacts.initContainer.image }}
  command:
    {{- toYaml .Values.artifacts.initContainer.command | nindent 4 }}
  env:
    - name: ARTIFACTS_DIR
      value: {{ .Values.artifacts.path | quote }}
    {{- with .Values.artifacts.initContainer.env }}
    {{- toYaml . | nindent 4 }}
    {{- end }}
  volumeMounts:
    - name: artifacts
      mountPath: {{ .Values.artifacts.path }}
  {{- with .Values.artifacts.initContainer.resources }}
  resources:
    {{- toYaml . | nindent 4 }}
  {{- end }}
{{- end }}
{{- end }}
