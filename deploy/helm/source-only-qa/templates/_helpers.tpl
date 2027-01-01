{{- define "qa.name" -}}{{ .Release.Name }}-source-only-qa{{- end -}}
{{- define "qa.labels" -}}
app.kubernetes.io/name: source-only-qa
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end -}}
{{- define "qa.security" -}}
allowPrivilegeEscalation: false
readOnlyRootFilesystem: true
capabilities: {drop: [ALL]}
{{- end -}}
