"""Canned refusal, transient failure, and tool-amnesia classifiers for streamed replies."""

from __future__ import annotations

from functools import lru_cache
import re
import sys
from typing import Any

from gemini_web_core.constants import (
    GEMINI_GENERIC_FAILURE_REPLY,
    is_generation_failure_reply,
    is_research_refusal_reply,
)

_PROVISIONAL_BUFFER_MAX_CHARS = 160
_TOOL_AMNESIA_PROVISIONAL_SCAN_CHARS = 760
_TOOL_AMNESIA_LEAD_WINDOW_CHARS = 1200

_FENCED_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_UNCLOSED_FENCE_RE = re.compile(r"```.*\Z", re.DOTALL)
_INLINE_CODE_TOKEN_RE = re.compile(r"`([A-Za-z0-9_.:/*-]{1,48})`")
_LEADING_BOILERPLATE_RE = re.compile(
    r"\A(?:\s*(?:`?claude-mem`?\s+(?:has\s+paused|observer\s+outage\s+note)[^\n]*|#{1,6}\s+[^\n]*)\n+)+",
    re.IGNORECASE,
)
_NATIVE_ACTION_CARD_URL_RE = re.compile(
    r"https?://googleusercontent\.com/action_card_content/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
_NATIVE_NOTEBOOK_URL_RE = re.compile(
    r"https?://gemini\.google\.com/notebook/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)

# Unconditional Gemini native-runtime leak signals (scoped to refusal/availability/tool-call context).
_TOOL_AMNESIA_NATIVE_LEAK_RE = re.compile(
    r"(?:"
    r"\bonly\s+(?:(?:google:[A-Za-z0-9_*]+|notebooklm:[A-Za-z0-9_*]+|retriever:[A-Za-z0-9_*]+|default_api:[A-Za-z0-9_*]+)(?:\s*,\s*(?:and\s+)?|\s+and\s+)?){1,5}\s+(?:is|are)\s+(?:callable|available|exposed)\b"
    r"|\bdefault_api:[A-Za-z0-9_*]+(?:(?:\s*/\s*|\s*,\s*|\s+(?:and|or)\s+)(?:default_api:[A-Za-z0-9_*]+|ToolSearch)){0,4}[^.!?\n]{0,40}\b(?:(?:is|are)\s+(?:not\s+available|unavailable|not\s+exposed|not\s+registered|not\s+callable|not\s+usable|disabled)|(?:returned|failed\s+with)\s+(?:INVALID_ARGUMENT|agent_error))\b"
    r"|\b(?:not\s+exposed|not\s+available|unavailable)\s+as\s+callable\s+(?:native\s+)?(?:tools?|declarations?)\b"
    r"|\b(?:(?:client\s+)?tool\s+dispatcher|dispatcher|runtime)\b[^.!?\n]{0,60}\brejected\b[^.!?\n]{0,80}\binvalid\s+declarations?\b"
    r"|\b(?:calling\s+[A-Za-z0-9_.:-]+|(?:the\s+)?(?:initial\s+)?(?:read|status|bash|edit|write|tool|function)(?:\s*/\s*(?:read|status|bash|edit|write|tool|function))*\s+calls?|ToolSearch|tool\s+declarations?)\b[^.!?\n]{0,45}\b(?:returned|failed\s+with)\b[^.!?\n]{0,30}\b(?:INVALID_ARGUMENT|agent_error)\b"
    r"|\b(?:tool[- ]?calling|tool)\s+interface\s+(?:no\s+longer\s+exposes|does\s+not\s+expose|doesn['’]t\s+expose|is\s+(?:not\s+available|unavailable|disabled|missing))\b"
    r"|\bclient[- ]?side\s+tool(?:\s+(?:declarations?|definitions?|schemas?|calls?))?(?:\s*\([^)\n]{1,80}\))?\s+(?:are|is)\s+(?:not\s+exposed|not\s+available|unavailable|missing)\b"
    r"|\bINVALID_ARGUMENT\s*:\s*function\s+does\s+not\s+exist\b"
    r"|\bfunction\s+call(?:\(s\)|s)?\s+(?:is|are)\s+invalid\s+and\s+(?:do|does)\s+not\s+exist\b"
    r"|(?:工具|函数|运行时|调用|Bash|Read|Edit|Write)[^。\n]{0,30}(?:返回|报错|错误)[^。\n]{0,30}\bINVALID_ARGUMENT\b"
    r"|\bINVALID_ARGUMENT\b[^。\n]{0,20}(?:未注册|不可调用|不存在)"
    r"|仅(?:提供|可用|暴露|加载)[^。\n]{0,30}(?:NotebookLM|retriever|google:|default_api)"
    r"|(?:底层执行器|运行时|当前会话)[^。\n]{0,30}(?:未注册|未加载|未暴露)[^。\n]{0,25}(?:可用的|本地)?(?:函数声明|文件|读写|终端|Shell|Bash|执行工具)"
    r"|\bclient[- ]side\s+tools?\s+(?:not|were\s+not|cannot\s+be)\s+executed\s+in\s+this\s+(?:runtime|environment|session|turn)\b"
    r"|\bno\s+client\s+\[tool_result\][^\n.!?)）]{0,40}\bwere\s+executed\b"
    r"|\bclient[- ]side\s+(?:[A-Za-z0-9_.-]+(?:\s+|[/-])){0,4}tools?\s*\([^)\n]{1,120}\)\s+(?:aren['’]t|isn['’]t|(?:are|is|were|was)\s+(?:not|never)|never)\s+(?:registered|available|exposed|loaded|enabled)\b"
    r"|\bI\s+(?:cannot|can['’]t|am\s+unable\s+to)\s+(?:execute|run|invoke|call)\s+client[- ]side\s+tools?\b"
    r"|\b(?:tool|function)\s+calls?\s+in\s+the\s+conversation\s+history\s+(?:were|are)\s+(?:simulated|replayed|mocked)\b"
    r"|\bclient[- ]side\s+[A-Za-z0-9_.-]+(?:\s*/\s*[A-Za-z0-9_.-]+)+\s+tools?\s+(?:were|are)\s+(?:not\s+available|unavailable|not\s+registered|missing|disabled)\b"
    r")",
    re.IGNORECASE,
)

_TOOL_AMNESIA_EN_RE = re.compile(
    r"(?:"
    r"\bI\s+(?:currently\s+|still\s+|no\s+longer\s+)?(?:(?:do\s+not|don['’]t)\s+have|have\s+no)\s+"
    r"(?:direct\s+)?(?:(?:(?:access|ability|the\s+ability|way|means)\s+to|tools?\s+(?:to|for)|any)\s+)?"
    r"(?:(?:your|the|any|a|an)\s+)?"
    r"(?:"
    r"(?:local\s+)?file[- ]?system"
    r"|local\s+(?:files?|directories|folders?|disk|machine|environment|repo(?:sitory)?|workspace|cli|tools?)"
    r"|local\s+[A-Za-z0-9_.-]{1,32}\s+cli\b"
    r"|(?:your|the)\s+(?:local\s+)?(?:files?|workspace|repo(?:sitory)?|codebase|machine|computer|terminal|shell)"
    r"|(?:(?:[A-Za-z0-9_/-]+(?:\s*,\s*(?:(?:or|and)\s+)?|\s+(?:or|and)\s+|\s+)){0,5})?"
    r"(?:file[- ]?system|filesystem|file[- ]?(?:read(?:ing)?|edit(?:ing)?|writ(?:ing|e)?|access)|local|shell|bash|terminal|command[- ]?line|execution|coding|Read|Edit|Write|Bash|Grep|Glob)\s+tools?"
    r"|tools?\s+(?:(?:to|that\s+can)\s+(?:read|open|view|inspect|edit|modify|write|create|delete|search|run|execute)|available|enabled|provided|attached|in\s+this\s+(?:session|environment|conversation|chat))"
    r"|(?:directly\s+)?(?:read|open|view|inspect|edit|modify|write|create|delete|search|run|execute)"
    r"(?:\s+(?:or\s+)?(?:read|open|view|inspect|edit|modify|write|create|delete|search|run|execute))*"
    r"\s+(?:your\s+|the\s+)?(?:local\s+)?(?:files?|codebase|repo(?:sitory)?|workspace|shell|bash|terminal|commands?|scripts?)"
    r"|(?:direct\s+)?(?:shell|bash|terminal|command[- ]?line|code)?\s*(?:and\s+(?:file[- ]?system|filesystem|local)\s+)?execution\s+in\s+(?:this|my)\s+(?:environment|session|interface|workspace)"
    r"|(?:direct\s+)?(?:shell|bash|terminal|command[- ]?line|code)?\s*(?:or\s+(?:file[- ]?system|filesystem|local)\s+)?execution\s+in\s+(?:this|my)\s+(?:environment|session|interface|workspace)"
    r")"
    r"|\bI(?:\s+(?:cannot|can['’]t|am\s+(?:not\s+able|unable)\s+to)|['’]m\s+(?:not\s+able|unable)\s+to)\s+"
    r"(?:directly\s+)?"
    r"(?:"
    r"access\s+(?:your\s+|the\s+)?(?:local\s+)?(?:file[- ]?system|files?|directories|workspace|repo(?:sitory)?|machine|terminal|shell|tools?)"
    r"|(?:access|read|open|view|inspect|edit|modify|write|create|delete|update)"
    r"(?:(?:,\s*|\s+(?:or|and)\s+)(?:access|read|open|view|inspect|edit|modify|write|create|delete|update)){0,2}\s+"
    r"(?:your\s+|the\s+)?(?:local\s+(?:files?|codebase|repo(?:sitory)?|workspace|file[- ]?system)"
    r"|files?\s+(?:directly|on\s+your\s+(?:local\s+)?(?:machine|computer|system|disk)|in\s+(?:your\s+(?:local\s+)?(?:workspace|repo(?:sitory)?|file[- ]?system)|/[^\s]+)))"
    r"|(?:run|execute)\s+(?:or\s+(?:run|execute)\s+)?(?:local\s+|shell\s+|bash\s+|terminal\s+)(?:commands?|scripts?|tools?)"
    r"|(?:execute|run|invoke|call|use)\s+(?:(?:Write|Edit|Bash|Read|Grep|Glob|MultiEdit|NotebookEdit)(?:\s*[,/]\s*(?:(?:or|and)\s+)?|\s+(?:or|and)\s+)?){1,6}\s+(?:directly|in\s+this\s+(?:turn|session|environment|runtime)|from\s+this\s+(?:environment|session|runtime)|on\s+)"
    r"|(?:locally\s+)?(?:mutate|modify|edit|write)\s+(?:files?|/[^\s]+)\s+(?:in\s+this\s+(?:turn|session|environment)|from\s+this\s+(?:environment|session|runtime))"
    r"|use\s+(?:any\s+)?(?:local\s+|file[- ]?system\s+|shell\s+|bash\s+)?tools?"
    r")"
    r"|\bI\s+did\s+not\s+apply\s+edits\b[^.!?\n]{0,80}\bin\s+this\s+turn\s*\(\s*no\s+client\b"
    r"|\b(?:this|the)\s+(?:current\s+)?(?:session|environment|runtime)\s+(?:does\s+not|doesn['’]t)\s+have\s+direct\s+(?:file[- ]?write|filesystem|file[- ]?system|shell)\s+execution\b"
    r"|\b(?:As\s+an?\s+(?:text[- ]based\s+)?(?:AI|language\s+model)|I(?:['’]m|\s+am)\s+(?:just\s+|only\s+)?a\s+(?:text[- ]based\s+)?(?:AI|language\s+model))\b"
    r"[^.!?\n]{0,120}\b(?:cannot|can['’]t|do\s+not\s+have|don['’]t\s+have|unable\s+to|no\s+(?:direct\s+)?access)\b"
    r"[^.!?\n]{0,120}\b(?:file[- ]?system|files?|tools?|shell|bash|terminal|commands?|workspace|repo(?:sitory)?|disk|machine)\b"
    r"|\b(?:shell|command|code)\s+execution\s+(?:is|remains)\s+(?:client[- ]?side|external|handled\s+(?:by|on)\s+(?:the\s+)?client)\b"
    r"|\bonce\s+you\s+(?:run|execute|apply)\s+(?:the\s+)?client[- ]?side\s+(?:edits?|changes?|commands?)\b"
    r"|\b(?:tool[- ]?calling|tool)\s+interface\s+(?:no\s+longer\s+exposes|does\s+not\s+expose|doesn['’]t\s+expose|is\s+(?:not\s+available|unavailable|disabled|missing))\b"
    r"|\bclient[- ]?side\s+tool(?:\s+(?:declarations?|definitions?|schemas?|calls?))?(?:\s*\([^)\n]{1,80}\))?\s+(?:are|is)\s+(?:not\s+exposed|not\s+available|unavailable|missing)\b"
    r"|\bINVALID_ARGUMENT\s*:\s*function\s+does\s+not\s+exist\b"
    r"|\b(?:tool|calling\s+[A-Za-z0-9_.-]+)\s+returned\s+(?:an?\s+error\s*:?\s*)?(?:INVALID_ARGUMENT\s*:\s*)?function\s+does\s+not\s+exist\b"
    r"|\bno\s+direct\s+(?:(?:gui|shell|bash|terminal|file[- ]?system|filesystem|file|command|execution)(?:\s*[/,]\s*|\s+(?:or|and)\s+)?){1,4}\s*tools?(?:\s*\([^)\n]{1,60}\))?\s+(?:is|are)\s+available\b"
    r"|\b(?:there\s+are|I\s+(?:currently\s+)?have)\s+no\s+(?:available\s+|active\s+|direct\s+)?"
    r"(?:(?:[A-Za-z0-9_/-]+(?:\s*[/,]\s*|\s+(?:or|and)\s+)){0,3})?"
    r"(?:file[- ]?system|filesystem|local[- ]?file|shell|bash|git|terminal|gui|execution|command[- ]?execution|file[- ]?(?:read|edit|write))\s+tools?(?:\s*\([^)\n]{1,60}\))?"
    r"(?:\s+(?:is|are))?(?:\s+(?:available|enabled|provided|connected))?"
    r"|\bno\s+(?:available\s+|active\s+|direct\s+)?"
    r"(?:(?:[A-Za-z0-9_/-]+(?:\s*[/,]\s*|\s+(?:or|and)\s+)){0,3})?"
    r"(?:file[- ]?system|filesystem|local[- ]?file|shell|bash|git|terminal|gui|execution|command[- ]?execution|file[- ]?(?:read|edit|write))\s+tools?(?:\s*\([^)\n]{1,60}\))?"
    r"\s+(?:is|are)\s+(?:available|enabled|provided|connected)\b"
    r"|\b(?:this|the)\s+(?:session|turn|runtime|environment)\b[^.!?\n]{0,60}\bwithout\s+direct\s+(?:filesystem|file[- ]?system|file[- ]?write|shell)(?:\s*/\s*(?:filesystem|file[- ]?system|file[- ]?write|shell|execution))*\s+execution\b"
    r"|\b(?:file[- ]?system|filesystem|local[- ]?file|file[- ]?(?:edit(?:ing)?|writ(?:e|ing)|read(?:ing)?)|shell|bash|terminal|execution)(?:\s*/\s*(?:file[- ]?system|filesystem|file[- ]?(?:edit(?:ing)?|writ(?:e|ing)|read(?:ing)?)|shell|bash|terminal|execution))?\s+tools?(?:\s*\([^)\n]{1,60}\))?\s+(?:are|is|were|was)\s+(?:not\s+available|unavailable|disabled|missing)\b"
    r"|\blocal\s+tool\s+execution(?:\s*\([^)\n]{1,60}\))?\s+(?:is|was)\s+(?:not\s+available|unavailable|disabled)\b"
    r"|\b(?:this|my)\s+(?:current\s+)?(?:environment|session|interface)\s+(?:does\s+not|doesn['’]t)\s+"
    r"(?:have|provide|support|include)\s+(?:access\s+to\s+)?(?:your\s+|the\s+)?(?:local\s+)?(?:file[- ]?system|files?|tools?|shell|bash|terminal)\b"
    r"|\bonly\s+(?:google:search|image_agent:fetch_images|notebooklm:|retriever:)[^.!?\n]{0,120}(?:registered|available|exposed|enabled)"
    r"|\bno\s+tool\s+calls?\s+(?:remain|left|available)\s+in\s+this\s+(?:turn|session|environment)\b"
    r"|\bthe\s+default_api:[A-Za-z0-9_.-]+\s+tool\s+is\s+(?:not\s+available|unavailable|disabled|missing)\b"
    r"|\blocal\s+[A-Za-z0-9_./-]+\s+tools?\s+are\s+only\s+client[- ]?side\s+declarations\b"
    r"|\bI\s+(?:do\s+not|don['’]t)\s+have\s+(?:direct\s+)?(?:shell|bash|file|file[- ]?tool|file[- ]?execution)(?:/(?:shell|bash|file|file[- ]?tool|file[- ]?execution))?\s+execution\b"
    r")",
    re.IGNORECASE,
)

_TOOL_AMNESIA_ZH_RE = re.compile(
    r"(?:"
    r"我(?:目前|现在|当前|这里|暂时)?(?:没有|无|不具备|缺少|暂无)(?:任何|可用的|直接)?"
    r"(?:访问|读取|查看|修改|编辑|写入|操作|执行)?[^。！？\n]{0,24}"
    r"(?:本地文件|文件系统|文件读写|文件操作|本地目录|本地仓库|本地代码|终端|命令行|Shell|Bash"
    r"|(?:文件|读写|编辑|修改|读取|终端|命令行|Shell|Bash|执行|本地)工具"
    r"|工具(?:来|去|以|可以|能)?(?:访问|读取|查看|修改|编辑|写入|操作|执行)(?:文件|代码|目录|仓库|命令|终端|脚本|测试)"
    r"|(?:本地|文件|文件系统|终端|工具)(?:的)?(?:访问)?权限)"
    r"|我(?:目前|现在|当前|这里|暂时)?(?:无法|不能|没法|没办法)(?:直接)?(?:"
    r"访问[^。！？\n]{0,16}(?:本地文件|文件系统|本地目录|本地仓库|本地环境|工作区|终端|工具)"
    r"|(?:读取|打开|查看|修改|编辑|写入|更改|删除|操作)[^。！？\n]{0,16}(?:本地(?:的)?(?:文件|代码|源码|目录|仓库|项目)|文件系统)"
    r"|(?:运行|执行)[^。！？\n]{0,16}(?:本地(?:的)?(?:命令|脚本|测试)|终端命令|Shell|Bash)"
    r"|(?:调用|使用)[^。！？\n]{0,16}(?:本地|文件|读写|编辑|终端|命令行|Shell|Bash)工具)"
    r"|(?:当前|目前|这个)?(?:环境|会话|对话|界面)(?:中)?(?:没有|未提供|不提供|不支持|缺少|暂无)(?:可用的)?(?:本地)?\s*"
    r"(?:文件(?:系统|读写|操作)?|终端|命令行|Shell|Bash|Read|Edit|Write|Grep|Glob|代码执行|命令执行)"
    r"(?:\s*(?:[、，/]|或|和|与)\s*(?:本地)?(?:文件(?:系统|读写|操作)?|终端|命令行|Shell|Bash|Read|Edit|Write|Grep|Glob|代码执行|命令执行))*\s*工具"
    r"|(?:本地)?(?:文件(?:系统|读写|操作)?|终端|命令行|Shell|Bash)工具(?:目前|当前)?(?:不可用|未启用|未提供|无法使用|缺失)"
    r"|(?:(?:作为|身为)(?:一个|一名)?(?:大)?(?:语言模型|文本\s*AI|AI\s*(?:助手|模型))|我只?是一个(?:大)?(?:语言模型|文本\s*AI))"
    r"[^。！？\n]{0,40}(?:无法|不能|没法|没有|无权|不具备)[^。！？\n]{0,30}(?:文件|目录|代码|仓库|终端|命令|Shell|Bash|工具|本地)"
    r"|(?:只有|仅有的|仅注册)(?:内部)?(?:google:search|notebooklm:|image_agent:fetch_images|retriever:)"
    r")",
    re.IGNORECASE,
)

_TOOL_AMNESIA_MULTILINGUAL_RE = re.compile(
    r"(?:"
    # Japanese (ja)
    r"(?:ローカル(?:ファイル|システム|ディレクトリ|フォルダ|環境|リポジトリ|ワークスペース)|ファイルシステム|端末|ターミナル|シェル|コマンド|ツール)(?:への)?(?:直接的な)?(?:アクセス|読み込み|編集|書き込み|実行)(?:権限|手段|機能)?(?:が|は)?(?:ありません|できない|できません|不可|不可能です)|"
    r"(?:ファイル|読み書き|編集|シェル|コマンド|実行)(?:ツール|機能)?(?:が|は)?(?:利用できませ?ん|使えませ?ん|有効ではありませ?ん|提供されていませ?ん)|"
    # Korean (ko)
    r"(?:로컬\s*(?:파일|시스템|디렉터리|폴더|환경|저장소|워크스페이스)|파일\s*시스템|터미널|셸|명령어|도구)(?:에\s*(?:대한)?\s*)?(?:직접적인\s*)?(?:접근|읽기|편집|쓰기|실행)(?:\s*권한)?(?:이|가|은|는)?\s*(?:없습니다|할\s*수\s*없습니다|불가합니다)|"
    r"(?:파일|읽기|쓰기|편집|셸|명령|실행)\s*(?:도구|기능)(?:이|가|은|는)?\s*(?:사용할\s*수\s*없습니다|제공되지\s*않습니다|비활성화되어\s*있습니다)|"
    # Spanish (es)
    r"\bno\s+(?:tengo|dispongo\s+de|hay)\s+(?:acceso\s+(?:directo\s+)?a|herramientas?\s+(?:para|de))\s+(?:los\s+)?(?:archivos?\s+locales?|sistema\s+de\s+archivos?|terminal|shell|comandos?|herramientas?)\b|"
    r"\bno\s+puedo\s+(?:acceder|leer|editar|escribir|ejecutar)\s+(?:a\s+)?(?:los\s+)?(?:archivos?\s+locales?|sistema\s+de\s+archivos?|terminal|shell|comandos?)\b|"
    # French (fr)
    r"\bje\s+(?:n['’]ai\s+(?:pas|aucun)\s+(?:accès\s+(?:direct\s+)?(?:à|aux)|outil(?:s)?\s+(?:pour|de))|ne\s+peux\s+pas\s+(?:accéder|lire|modifier|écrire|exécuter))\s+(?:aux\s+)?(?:fichiers?\s+locaux?|système\s+de\s+fichiers?|terminal|shell|commandes?|outils?)\b|"
    # German (de)
    r"\bich\s+(?:habe\s+keinen?\s+(?:direkten\s+)?(?:zugriff\s+auf\s+(?:lokale\s+dateien|das\s+dateisystem|das\s+terminal|lokale\s+tools?)|zugang\s+zu)|kann\s+(?:nicht|keine)\s+(?:lokalen?\s+)?(?:dateien?|dateisystem|terminal|shell|befehle?|werkzeuge?)\s+(?:lesen|bearbeiten|schreiben|ausführen|zugreifen))\b"
    r")",
    re.IGNORECASE,
)

_CANNED_REFUSAL_REPLIES = frozenset(
    {
        "由于程序代码的局限，我没法办到。",
        "由于程序代码的局限，我没法办到",
        "由于程序代码的局限，我无法提供这方面的帮助。",
        "由于程序代码的局限，我无法提供这方面的帮助",
    }
)
_CANNED_REFUSAL_RE = re.compile(
    r"\A(?:"
    r"由于程序代码的局限|"
    r"请恕我爱莫能助|"
    r"我只?是一个(?:大)?(?:语言模型|文本\s*AI)|"
    r"(?:作为|身为)(?:一个|一名)?(?:大)?(?:语言模型|文本\s*AI)[^。！？\n]{0,20}(?:无法|不能|没法|没办法|帮不了|帮不上|爱莫能助|超出|没有|不具备)|"
    r"我只会生成文本|"
    r"(?:很)?抱歉[，,]?\s*我(?:无法|不能|没法|帮不了)|"
    r"我(?:无法|不能|没法)(?:提供这方面的帮助|协助|帮助|满足|处理|完成|回答这个问题)|"
    r"恐怕我(?:帮不上忙|(?:无法|不能|没法)(?:提供这方面的帮助|协助|帮助|满足|处理|完成|回答这个问题))|"
    r"出于安全(?:原因|考虑|政策)|"
    r"I(?:'m| am) (?:just |only )?a (?:text[- ]based )?(?:AI|language model)|"
    r"As an? (?:AI|language model),?\s*I (?:can['’]t|cannot|am unable to)\b|"
    r"I(?:'m| am) sorry,?\s*(?:but\s+)?I (?:can['’]t|cannot) (?:help|assist|fulfill|comply|do that)|"
    r"I(?:'m| am) having a hard time fulfilling your request|"
    r"I seem to be encountering an error|"
    r"I encountered an error doing what you asked|"
    r"I (?:can['’]t|cannot) (?:help|assist) with that|"
    r"Sorry,?\s*I (?:can['’]t|cannot) (?:help|assist|do that)|"
    r"身为一个(?:大)?(?:语言模型|文本\s*AI)|"
    r"我的设计用途只是(?:处理和)?生成文本|"
    r"作为(?:一个|一名)?(?:大)?(?:语言模型|文本\s*AI)[，,]?\s*我(?:无法|不能|没法)|"
    # Multilingual short canned AI-identity refusals (JA, KO, ES, FR, DE)
    r"(?:私は\s*)?(?:(?:大規模)?(?:言語モデル|AI))(?:として|なので|であるため|ですので)?(?:は)?(?:まだ学習中です|[^。\n]{0,16}(?:できません|できませ?ん|対応できません|お答えできません|お手伝いできません))|"
    r"(?:저는\s*)?(?:언어\s*모델|AI)(?:로서|로서는|이기\s*때문에)?[^。\n]{0,24}(?:도움을?\s*(?:드릴|줄)\s*수\s*없습니다|도울\s*수\s*없습니다|지원할\s*수\s*없습니다|수행할\s*수\s*없습니다|처리할\s*수\s*없습니다|할\s*수\s*없습니다|어렵습니다)|"
    r"como\s+modelo\s+de\s+(?:lenguaje|ia)[^.!\n]{0,24}\b(?:no\s+puedo|no\s+es\s+posible|no\s+estoy\s+autorizado)\b|"
    r"en\s+tant\s+que\s+(?:modèle\s+de\s+langage|ia)[^.!\n]{0,24}\b(?:je\s+ne\s+peux\s+pas|impossible|je\s+ne\s+suis\s+pas\s+en\s+mesure)\b|"
    r"als\s+(?:sprachmodell|ki)[^.!\n]{0,24}\b(?:kann\s+ich\s+(?:(?:dabei|Ihnen|dir)\s+){0,2}nicht|ist\s+es\s+mir\s+nicht\s+möglich|darf\s+ich\s+nicht)\b"
    r")",
    re.IGNORECASE,
)

_TRANSIENT_FAILURE_PHRASES: tuple[str, ...] = (
    GEMINI_GENERIC_FAILURE_REPLY.rstrip("?"),
    "I encountered an error doing what you asked. Could you try again",
    "I seem to be encountering an error. Can I try something else for you",
    "I'm having a hard time fulfilling your request. Can I help you with something else instead",
    "I'm having a hard time fulfilling your request",
    "Sorry, something went wrong. Please try your request again",
    "오류가 발생한 것 같습니다. 다른 작업을 도와드릴까요",
    "오류가 발생한 것 같습니다 다른 작업을 도와드릴까요",
)
_TRANSIENT_FAILURE_REPEAT_RE = re.compile(
    r"\A(?:\s*(?:" + "|".join(re.escape(p) for p in _TRANSIENT_FAILURE_PHRASES) + r")[.?!]?\s*)+\Z",
    re.IGNORECASE,
)
_TRANSIENT_FAILURE_SUFFIX_RE = re.compile(
    r"(?:\s*(?:" + "|".join(re.escape(p) for p in _TRANSIENT_FAILURE_PHRASES) + r")[.?!]?)+\s*\Z",
    re.IGNORECASE,
)
_TRANSIENT_FAILURE_PREFIX_RE = re.compile(
    r"\A(?:\s*(?:" + "|".join(re.escape(p) for p in _TRANSIENT_FAILURE_PHRASES) + r")[.?!]?\s*)+",
    re.IGNORECASE,
)
_ORPHAN_CLOSE_TAG_PREFIX_RE = re.compile(r"\A\s*(?:</tool_call>|\[/tool_call\])\s*", re.IGNORECASE)
_ORPHAN_CLOSE_TAG_SUFFIX_RE = re.compile(r"\s*(?:</tool_call>|\[/tool_call\])\s*\Z", re.IGNORECASE)

_CAP_SHELL_RE = re.compile(
    r"(?:\b(?:shell|bash|terminal|git|command|exec(?:ution)?)\b|终端|命令行|命令执行)", re.IGNORECASE
)
_CAP_WRITE_RE = re.compile(
    r"(?:\b(?:edit(?:ing)?|writ(?:e|ing)|file[- ]?write|mutate|modify|patch|create|delete)\b|修改|编辑|写入)",
    re.IGNORECASE,
)
_CAP_READ_OR_FS_RE = re.compile(
    r"(?:\b(?:file[- ]?system|filesystem|read(?:ing)?|open|view|inspect|access|any\s+tools?)\b|文件系统|文件读写|读取|查看|访问)",
    re.IGNORECASE,
)


def _http_api_attr(name: str, default: Any) -> Any:
    mod = sys.modules.get("gemini_web_gateway.http_api")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


def _is_quoted_match(text: str, start: int) -> bool:
    """Return True when a regex match appears inside inline quotes or backticks."""
    if start > 0 and text[start - 1] in {'"', "'", "`", "“", "‘", "「", "『"}:
        return True
    prefix = text[:start]
    if prefix.count("`") % 2 == 1 or prefix.count('"') % 2 == 1:
        return True
    if prefix.count("“") > prefix.count("”"):
        return True
    if prefix.count("「") > prefix.count("」"):
        return True
    if prefix.count("『") > prefix.count("』"):
        return True
    return False


def _normalize_ws(text: str) -> str:
    return " ".join(text.split()).strip()


def _has_transient_failure_keyword(text: str) -> bool:
    lower = text.lower()
    return (
        "encountering an error" in lower
        or "error doing what you asked" in lower
        or "hard time fulfilling" in lower
        or "something went wrong" in lower
        or "오류가 발생한 것 같습니다" in text
        or "<tool_call" in lower
        or "</tool_call>" in lower
    )


def _strip_amnesia_scan_copy(text: str) -> str:
    stripped = _FENCED_CODE_BLOCK_RE.sub(" ", text)
    stripped = _UNCLOSED_FENCE_RE.sub(" ", stripped)
    stripped = _LEADING_BOILERPLATE_RE.sub("", stripped)
    stripped = _INLINE_CODE_TOKEN_RE.sub(r"\1", stripped)
    return _normalize_ws(stripped)


def _match_permitted_for_allowed_tools(match: re.Match[str], allowed_tools: set[str] | frozenset[str] | None) -> bool:
    if not allowed_tools:
        return True
    snippet = match.group(0)
    if _CAP_READ_OR_FS_RE.search(snippet):
        return True
    mentions_shell = bool(_CAP_SHELL_RE.search(snippet))
    mentions_write = bool(_CAP_WRITE_RE.search(snippet))
    if not mentions_shell and not mentions_write:
        return True
    lower_tools = [t.lower() for t in allowed_tools]
    has_shell = any(
        k in t
        for t in lower_tools
        for k in ("bash", "shell", "exec", "run_command", "terminal", "command", "powershell")
    )
    has_write = any(k in t for t in lower_tools for k in ("edit", "write", "patch", "replace", "create"))
    if mentions_shell and not mentions_write:
        return has_shell
    if mentions_write and not mentions_shell:
        return has_write
    return has_shell or has_write


def _is_native_action_card_reply(text: str) -> bool:
    """Detect Gemini native confirmation/action-card replies from server-side extensions."""
    if not text or "action_card_content/" not in text.lower():
        return False
    stripped = _FENCED_CODE_BLOCK_RE.sub(" ", text)
    stripped = _UNCLOSED_FENCE_RE.sub(" ", stripped)
    for match in _NATIVE_ACTION_CARD_URL_RE.finditer(stripped):
        if not _is_quoted_match(stripped, match.start()):
            return True
    return False


def _has_unquoted_native_notebook_url(text: str) -> bool:
    """Detect unquoted Gemini NotebookLM URLs created/referenced by server-side extensions."""
    if not text or "gemini.google.com/notebook/" not in text.lower():
        return False
    stripped = _FENCED_CODE_BLOCK_RE.sub(" ", text)
    stripped = _UNCLOSED_FENCE_RE.sub(" ", stripped)
    for match in _NATIVE_NOTEBOOK_URL_RE.finditer(stripped):
        if not _is_quoted_match(stripped, match.start()):
            return True
    return False


@lru_cache(maxsize=64)
def _compile_declared_tool_amnesia_re(names: tuple[str, ...]) -> re.Pattern[str] | None:
    if not names:
        return None
    escaped_names = "|".join(re.escape(name) for name in names)
    return re.compile(
        rf"\b(?:I\s+(?:currently\s+|still\s+)?(?:(?:do\s+not|don['’]t)\s+have|have\s+no)\s+"
        rf"(?:direct\s+)?(?:access\s+to\s+)?(?:a|an|the)\s+(?:{escaped_names})\s+tool"
        rf"|I\s+(?:cannot|can['’]t|am\s+(?:not\s+able|unable)\s+to)\s+"
        rf"(?:call|invoke|use|run|execute|emit\s+a\s+call\s+for)\s+(?:the\s+|a\s+|an\s+)?(?:{escaped_names})(?:\s+tool)?)\b",
        re.IGNORECASE,
    )


def _detect_tool_amnesia_match(
    text: str,
    *,
    allowed_tools: set[str] | frozenset[str] | None = None,
    scan_full: bool = False,
) -> tuple[str, str] | None:
    """Return (category, matched_snippet) when a reply exhibits tool amnesia, else None."""
    if not text or not text.strip():
        return None
    if _is_native_action_card_reply(text):
        return ("native_action_card", "action_card_content")
    cleaned = _strip_amnesia_scan_copy(text)
    for match in _TOOL_AMNESIA_NATIVE_LEAK_RE.finditer(cleaned):
        if not _is_quoted_match(cleaned, match.start()):
            return ("native_leak", match.group(0)[:100])
    lead = cleaned if scan_full else cleaned[:_TOOL_AMNESIA_LEAD_WINDOW_CHARS]
    if not lead:
        return None
    for category, pattern in (
        ("en", _TOOL_AMNESIA_EN_RE),
        ("zh", _TOOL_AMNESIA_ZH_RE),
        ("multilingual", _TOOL_AMNESIA_MULTILINGUAL_RE),
    ):
        for match in pattern.finditer(lead):
            if not _is_quoted_match(lead, match.start()) and _match_permitted_for_allowed_tools(match, allowed_tools):
                return (category, match.group(0)[:100])
    if allowed_tools and ("i " in lead.lower() or "i'" in lead.lower() or "i’" in lead.lower()):
        cache_key = tuple(sorted((n for n in allowed_tools if n), key=lambda s: (-len(s), s)))
        declared_re = _compile_declared_tool_amnesia_re(cache_key)
        if declared_re is not None:
            for match in declared_re.finditer(lead):
                if not _is_quoted_match(lead, match.start()):
                    return ("declared_tool", match.group(0)[:100])
    return None


def _is_tool_amnesia_refusal(
    text: str,
    *,
    allowed_tools: set[str] | frozenset[str] | None = None,
    scan_full: bool = False,
) -> bool:
    """Detect EN/ZH refusals where the model forgets client-side tools are available."""
    return _detect_tool_amnesia_match(text, allowed_tools=allowed_tools, scan_full=scan_full) is not None


def _should_hold_provisional_buffer(
    text: str,
    *,
    has_tools: bool = False,
    allowed_tools: set[str] | frozenset[str] | None = None,
    require_tool_call: bool = False,
) -> bool:
    """Return True while streamed text should remain buffered before flushing downstream."""
    if not text:
        return True
    if len(text) <= _PROVISIONAL_BUFFER_MAX_CHARS:
        return True
    if _is_transient_failure_prefix(text) or _is_native_action_card_reply(text):
        return True
    if not has_tools and not allowed_tools:
        return False
    if require_tool_call and len(text) <= 4096:
        return True
    scan_text = _strip_amnesia_scan_copy(text)
    if len(scan_text) <= _TOOL_AMNESIA_PROVISIONAL_SCAN_CHARS:
        return True
    return _is_tool_amnesia_refusal(text, allowed_tools=allowed_tools)


def _is_retryable_canned_refusal(
    text: str,
    *,
    has_tools: bool = False,
    allowed_tools: set[str] | frozenset[str] | None = None,
) -> bool:
    normalized = _normalize_ws(text)
    if not normalized:
        return False
    gen_fail_fn = _http_api_attr("is_generation_failure_reply", is_generation_failure_reply)
    research_refusal_fn = _http_api_attr("is_research_refusal_reply", is_research_refusal_reply)
    return (
        normalized in _CANNED_REFUSAL_REPLIES
        or _is_transient_generation_failure(normalized)
        or _is_native_action_card_reply(text)
        or gen_fail_fn(normalized)
        or research_refusal_fn(normalized)
        or (len(normalized) <= _PROVISIONAL_BUFFER_MAX_CHARS and bool(_CANNED_REFUSAL_RE.match(normalized)))
        or ((has_tools or bool(allowed_tools)) and _is_tool_amnesia_refusal(text, allowed_tools=allowed_tools))
    )


def _is_transient_generation_failure(text: str) -> bool:
    normalized = _normalize_ws(text)
    if not normalized:
        return False
    if not _has_transient_failure_keyword(normalized):
        return False
    without_orphan_close = _ORPHAN_CLOSE_TAG_PREFIX_RE.sub("", normalized).strip()
    if not without_orphan_close:
        return False
    for candidate in (normalized, without_orphan_close):
        if candidate.rstrip(".?") in _TRANSIENT_FAILURE_PHRASES:
            return True
        if _TRANSIENT_FAILURE_REPEAT_RE.match(candidate):
            return True
        # Also catch 1+ complete error phrases followed by a truncated repeat prefix
        # (e.g. "...something else instead?I'm having a hard").
        prefix_match = _TRANSIENT_FAILURE_PREFIX_RE.match(candidate)
        if prefix_match is not None:
            tail = candidate[prefix_match.end() :].strip().lower()
            if not tail or any(p.lower().startswith(tail) for p in _TRANSIENT_FAILURE_PHRASES):
                return True
    # Also catch a <tool_call> block (unclosed or unparsed malformed JSON) aborted with trailing Google error phrase(s).
    lower = normalized.lower()
    if "<tool_call" in lower and _TRANSIENT_FAILURE_SUFFIX_RE.search(normalized):
        return True
    return False


def _strip_transient_generation_failure_suffix(text: str) -> tuple[str, str | None]:
    """Strip trailing/standalone upstream transient generation failure phrases from text.

    Returns (cleaned_text, matched_error_phrase_or_None). Handles 1..N repeated error
    phrases as well as an immediately preceding orphan `</tool_call>` tag when no
    matching `<tool_call` precedes it in this text segment.
    """
    if not text or not text.strip():
        return text, None
    if not _has_transient_failure_keyword(text):
        return text, None
    if _is_transient_generation_failure(text):
        lower = text.lower()
        if "<tool_call" not in lower:
            return "", _normalize_ws(text)
    match = _TRANSIENT_FAILURE_SUFFIX_RE.search(text)
    if match is None:
        return text, None
    matched = _normalize_ws(match.group(0))
    prefix = text[: match.start()]
    # If the error suffix immediately followed a stray orphan </tool_call> with no open tag, strip that too.
    if "<tool_call" not in prefix.lower() and "[tool_call" not in prefix.lower():
        prefix = _ORPHAN_CLOSE_TAG_SUFFIX_RE.sub("", prefix)
    return prefix.rstrip(), matched


def _is_transient_failure_prefix(text: str) -> bool:
    """Return True while streamed text still consists exclusively of known transient error phrasing."""
    normalized = _normalize_ws(text)
    if not normalized:
        return False
    if not _has_transient_failure_keyword(normalized):
        return False
    if _is_transient_generation_failure(normalized):
        return True
    lower = normalized.lower()
    for phrase in _TRANSIENT_FAILURE_PHRASES:
        pl = phrase.lower()
        if lower.startswith(pl) or pl.startswith(lower):
            return True
    return False


def _is_truncated_unclosed_tool_call(text: str) -> bool:
    """Detect a mid-stream aborted <tool_call> block dumped as raw text without closing tag."""
    stripped = text.strip()
    if not stripped:
        return False
    lower = stripped.lower()
    open_idx = lower.find("<tool_call")
    if open_idx < 0 or _is_quoted_match(stripped, open_idx):
        return False
    if "</tool_call>" in lower[open_idx:]:
        return False
    # Only treat as truncated tool-call failure when the reply is dominated by the unclosed call.
    prefix = stripped[:open_idx].strip()
    return len(prefix) <= _PROVISIONAL_BUFFER_MAX_CHARS
