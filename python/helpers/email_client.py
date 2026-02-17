import asyncio
import email
import email.encoders
import email.mime.multipart
import email.mime.text
import email.mime.base
import email.mime.application
import email.utils
import mimetypes
import os
import re
import smtplib
import ssl as ssl_module
import time
import uuid
from dataclasses import dataclass, field
from email.header import decode_header
from email.message import Message as EmailMessage
from fnmatch import fnmatch
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import html2text
from bs4 import BeautifulSoup
from imapclient import IMAPClient

from python.helpers import files
from python.helpers.errors import RepairableException, format_error
from python.helpers.print_style import PrintStyle


# ---------------------------------------------------------------------------
# Retry / backoff helper
# ---------------------------------------------------------------------------
async def _retry_with_backoff(
    func: Callable,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    label: str = "operation",
) -> Any:
    """Execute *func* with exponential backoff on transient failures."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return await func()
        except (ConnectionError, TimeoutError, OSError, smtplib.SMTPServerDisconnected) as exc:
            last_exc = exc
            if attempt < max_retries:
                delay = min(base_delay * (2 ** attempt), max_delay)
                PrintStyle.warning(
                    f"Retry {attempt + 1}/{max_retries} for {label} "
                    f"after {delay:.1f}s – {exc}"
                )
                await asyncio.sleep(delay)
            else:
                raise
        except Exception:
            raise
    raise last_exc  # type: ignore[misc]


@dataclass
class Message:
    """Email message representation with sender, subject, body, and attachments."""
    sender: str
    subject: str
    body: str
    attachments: List[str]
    # --- Elite-level additions ---
    message_id: str = ""
    date: str = ""
    to: str = ""
    cc: str = ""
    bcc: str = ""
    reply_to: str = ""
    in_reply_to: str = ""
    references: str = ""
    folder: str = "INBOX"
    uid: Optional[int] = None
    flags: List[str] = field(default_factory=list)
    has_attachments: bool = False
    content_type: str = "text/plain"
    html_body: str = ""


@dataclass
class SendResult:
    """Result of a send operation."""
    success: bool
    message_id: str = ""
    error: str = ""
    recipients_refused: Dict[str, Any] = field(default_factory=dict)


class EmailClient:
    """
    Async email client for reading and sending messages via IMAP, Exchange, and SMTP.

    Supports:
        - Reading from IMAP and Exchange with folder selection
        - Sending via SMTP with TLS/SSL/STARTTLS
        - Message management: mark read/unread, delete, move, copy
        - Advanced filtering: sender, subject, date, has_attachments, body, CC
        - Reply/forward helpers
        - Retry with exponential backoff on transient failures
    """

    def __init__(
        self,
        account_type: str = "imap",
        server: str = "",
        port: int = 993,
        username: str = "",
        password: str = "",
        options: Optional[Dict[str, Any]] = None,
        # SMTP configuration (for sending)
        smtp_server: str = "",
        smtp_port: int = 587,
        smtp_username: str = "",
        smtp_password: str = "",
        smtp_use_tls: bool = True,
    ):
        """
        Initialize email client with connection parameters.

        Args:
            account_type: Type of account - "imap", "exchange", or "smtp" (send-only)
            server: Mail server address (e.g., "imap.gmail.com")
            port: Server port (default 993 for IMAP SSL)
            username: Email account username
            password: Email account password
            options: Optional configuration dict with keys:
                - ssl: Use SSL/TLS (default: True)
                - timeout: Connection timeout in seconds (default: 30)
                - max_retries: Retry count on transient failures (default: 3)
                - retry_delay: Base delay between retries in seconds (default: 1.0)
            smtp_server: SMTP server address (defaults to *server* if empty)
            smtp_port: SMTP port (default 587 for STARTTLS, use 465 for SSL)
            smtp_username: SMTP username (defaults to *username* if empty)
            smtp_password: SMTP password (defaults to *password* if empty)
            smtp_use_tls: Whether to use STARTTLS (True) or direct SSL (False for port 465)
        """
        self.account_type = account_type.lower()
        self.server = server
        self.port = port
        self.username = username
        self.password = password
        self.options = options or {}

        # Default options
        self.ssl = self.options.get("ssl", True)
        self.timeout = self.options.get("timeout", 30)
        self.max_retries = self.options.get("max_retries", 3)
        self.retry_delay = self.options.get("retry_delay", 1.0)

        # SMTP configuration
        self.smtp_server = smtp_server or server
        self.smtp_port = smtp_port
        self.smtp_username = smtp_username or username
        self.smtp_password = smtp_password or password
        self.smtp_use_tls = smtp_use_tls

        self.client: Optional[IMAPClient] = None
        self.exchange_account = None
        self._smtp_client: Optional[smtplib.SMTP] = None

    async def connect(self) -> None:
        """Establish connection to email server."""
        try:
            if self.account_type == "imap":
                await self._connect_imap()
            elif self.account_type == "exchange":
                await self._connect_exchange()
            else:
                raise RepairableException(
                    f"Unsupported account type: {self.account_type}. "
                    "Supported types: 'imap', 'exchange'"
                )
        except Exception as e:
            err = format_error(e)
            PrintStyle.error(f"Failed to connect to email server: {err}")
            raise RepairableException(f"Email connection failed: {err}") from e

    async def _connect_imap(self) -> None:
        """Establish IMAP connection."""
        loop = asyncio.get_event_loop()

        def _sync_connect():
            client = IMAPClient(self.server, port=self.port, ssl=self.ssl, timeout=self.timeout)
            # Increase line length limit to handle large emails (default is 10000)
            # This fixes "line too long" errors for emails with large headers or embedded content
            client._imap._maxline = 100000
            client.login(self.username, self.password)
            return client

        self.client = await loop.run_in_executor(None, _sync_connect)
        PrintStyle.standard(f"Connected to IMAP server: {self.server}")

    async def _connect_exchange(self) -> None:
        """Establish Exchange connection."""
        try:
            from exchangelib import Account, Configuration, Credentials, DELEGATE

            loop = asyncio.get_event_loop()

            def _sync_connect():
                creds = Credentials(username=self.username, password=self.password)
                config = Configuration(server=self.server, credentials=creds)
                return Account(
                    primary_smtp_address=self.username,
                    config=config,
                    autodiscover=False,
                    access_type=DELEGATE
                )

            self.exchange_account = await loop.run_in_executor(None, _sync_connect)
            PrintStyle.standard(f"Connected to Exchange server: {self.server}")
        except ImportError as e:
            raise RepairableException(
                "exchangelib not installed. Install with: pip install exchangelib>=5.4.3"
            ) from e

    async def disconnect(self) -> None:
        """Clean up all connections (IMAP, Exchange, SMTP)."""
        try:
            if self.client:
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(None, self.client.logout)
                self.client = None
                PrintStyle.standard("Disconnected from IMAP server")
            if self.exchange_account:
                self.exchange_account = None
                PrintStyle.standard("Disconnected from Exchange server")
            if self._smtp_client:
                try:
                    self._smtp_client.quit()
                except Exception:
                    pass
                self._smtp_client = None
                PrintStyle.standard("Disconnected from SMTP server")
        except Exception as e:
            PrintStyle.error(f"Error during disconnect: {format_error(e)}")

    # ------------------------------------------------------------------
    # SMTP Sending
    # ------------------------------------------------------------------
    async def connect_smtp(self) -> None:
        """Establish SMTP connection for sending emails."""
        loop = asyncio.get_event_loop()

        def _sync_connect():
            if self.smtp_port == 465 or not self.smtp_use_tls:
                # Direct SSL connection
                context = ssl_module.create_default_context()
                client = smtplib.SMTP_SSL(
                    self.smtp_server, self.smtp_port,
                    timeout=self.timeout, context=context,
                )
            else:
                # STARTTLS connection
                client = smtplib.SMTP(
                    self.smtp_server, self.smtp_port, timeout=self.timeout,
                )
                client.ehlo()
                context = ssl_module.create_default_context()
                client.starttls(context=context)
                client.ehlo()

            client.login(self.smtp_username, self.smtp_password)
            return client

        async def _do_connect():
            return await loop.run_in_executor(None, _sync_connect)

        self._smtp_client = await _retry_with_backoff(
            _do_connect,
            max_retries=self.max_retries,
            base_delay=self.retry_delay,
            label="SMTP connect",
        )
        PrintStyle.standard(f"Connected to SMTP server: {self.smtp_server}:{self.smtp_port}")

    async def send_message(
        self,
        to: str | List[str],
        subject: str,
        body: str,
        cc: str | List[str] | None = None,
        bcc: str | List[str] | None = None,
        reply_to: str = "",
        in_reply_to: str = "",
        references: str = "",
        html_body: str = "",
        attachment_paths: List[str] | None = None,
        from_address: str = "",
    ) -> SendResult:
        """
        Send an email via SMTP.

        Args:
            to: Recipient address(es)
            subject: Email subject
            body: Plain-text body
            cc: CC address(es)
            bcc: BCC address(es)
            reply_to: Reply-To header
            in_reply_to: In-Reply-To header (for threading)
            references: References header (for threading)
            html_body: Optional HTML body (sends multipart/alternative)
            attachment_paths: List of file paths to attach
            from_address: Sender address (defaults to username)

        Returns:
            SendResult with success status and message_id
        """
        if not self._smtp_client:
            await self.connect_smtp()

        from_addr = from_address or self.smtp_username

        # Normalise recipients to lists
        to_list = [to] if isinstance(to, str) else list(to)
        cc_list = [cc] if isinstance(cc, str) else list(cc or [])
        bcc_list = [bcc] if isinstance(bcc, str) else list(bcc or [])
        all_recipients = to_list + cc_list + bcc_list

        # Build message
        msg = email.mime.multipart.MIMEMultipart("mixed")
        msg["From"] = from_addr
        msg["To"] = ", ".join(to_list)
        if cc_list:
            msg["Cc"] = ", ".join(cc_list)
        msg["Subject"] = subject
        msg["Date"] = email.utils.formatdate(localtime=True)
        msg_id = email.utils.make_msgid()
        msg["Message-ID"] = msg_id
        if reply_to:
            msg["Reply-To"] = reply_to
        if in_reply_to:
            msg["In-Reply-To"] = in_reply_to
        if references:
            msg["References"] = references

        # Body — plain + optional HTML as multipart/alternative
        if html_body:
            alt = email.mime.multipart.MIMEMultipart("alternative")
            alt.attach(email.mime.text.MIMEText(body, "plain", "utf-8"))
            alt.attach(email.mime.text.MIMEText(html_body, "html", "utf-8"))
            msg.attach(alt)
        else:
            msg.attach(email.mime.text.MIMEText(body, "plain", "utf-8"))

        # Attachments
        for path in (attachment_paths or []):
            if not os.path.isfile(path):
                PrintStyle.warning(f"Attachment not found, skipping: {path}")
                continue
            ctype, encoding = mimetypes.guess_type(path)
            if ctype is None:
                ctype = "application/octet-stream"
            maintype, subtype = ctype.split("/", 1)
            with open(path, "rb") as fp:
                part = email.mime.base.MIMEBase(maintype, subtype)
                part.set_payload(fp.read())
            email.encoders.encode_base64(part)
            part.add_header(
                "Content-Disposition", "attachment",
                filename=os.path.basename(path),
            )
            msg.attach(part)

        # Send with retry
        loop = asyncio.get_event_loop()

        def _do_send():
            return self._smtp_client.sendmail(from_addr, all_recipients, msg.as_string())  # type: ignore

        try:
            async def _send():
                return await loop.run_in_executor(None, _do_send)

            refused = await _retry_with_backoff(
                _send,
                max_retries=self.max_retries,
                base_delay=self.retry_delay,
                label="SMTP send",
            )
            PrintStyle.standard(f"Email sent to {', '.join(to_list)} — {subject}")
            return SendResult(success=True, message_id=msg_id, recipients_refused=refused or {})
        except Exception as e:
            err = format_error(e)
            PrintStyle.error(f"Failed to send email: {err}")
            return SendResult(success=False, error=err)

    async def reply(
        self,
        original: "Message",
        body: str,
        html_body: str = "",
        attachment_paths: List[str] | None = None,
        reply_all: bool = False,
    ) -> SendResult:
        """Reply to an existing message, preserving threading headers."""
        to = original.reply_to or original.sender
        cc: List[str] = []
        if reply_all and original.cc:
            cc = [addr.strip() for addr in original.cc.split(",") if addr.strip()]

        refs = original.references
        if original.message_id:
            refs = f"{refs} {original.message_id}".strip() if refs else original.message_id

        return await self.send_message(
            to=to,
            subject=f"Re: {original.subject}" if not original.subject.lower().startswith("re:") else original.subject,
            body=body,
            cc=cc or None,
            html_body=html_body,
            attachment_paths=attachment_paths,
            in_reply_to=original.message_id,
            references=refs,
        )

    async def forward(
        self,
        original: "Message",
        to: str | List[str],
        body: str = "",
        html_body: str = "",
        attachment_paths: List[str] | None = None,
    ) -> SendResult:
        """Forward an existing message to new recipients."""
        fwd_body = f"{body}\n\n---------- Forwarded message ----------\nFrom: {original.sender}\nDate: {original.date}\nSubject: {original.subject}\n\n{original.body}"
        all_attachments = list(original.attachments) + list(attachment_paths or [])
        return await self.send_message(
            to=to,
            subject=f"Fwd: {original.subject}" if not original.subject.lower().startswith("fwd:") else original.subject,
            body=fwd_body,
            html_body=html_body,
            attachment_paths=all_attachments,
        )

    # ------------------------------------------------------------------
    # Folder Management (IMAP)
    # ------------------------------------------------------------------
    async def list_folders(self) -> List[Dict[str, Any]]:
        """List all available IMAP folders/mailboxes."""
        if not self.client:
            raise RepairableException("IMAP client not connected. Call connect() first.")
        loop = asyncio.get_event_loop()

        def _sync_list():
            raw = self.client.list_folders()  # type: ignore
            result = []
            for flags, delimiter, name in raw:
                result.append({
                    "name": name,
                    "delimiter": delimiter.decode() if isinstance(delimiter, bytes) else str(delimiter),
                    "flags": [f.decode() if isinstance(f, bytes) else str(f) for f in flags],
                })
            return result

        return await loop.run_in_executor(None, _sync_list)

    async def select_folder(self, folder: str = "INBOX", readonly: bool = False) -> Dict[str, Any]:
        """Select an IMAP folder for subsequent operations."""
        if not self.client:
            raise RepairableException("IMAP client not connected. Call connect() first.")
        loop = asyncio.get_event_loop()

        def _sync_select():
            info = self.client.select_folder(folder, readonly=readonly)  # type: ignore
            return {k.decode() if isinstance(k, bytes) else str(k): v for k, v in info.items()}

        result = await loop.run_in_executor(None, _sync_select)
        PrintStyle.standard(f"Selected folder: {folder}")
        return result

    # ------------------------------------------------------------------
    # Message Actions (IMAP)
    # ------------------------------------------------------------------
    async def mark_read(self, uids: List[int]) -> None:
        """Mark messages as read (add \\Seen flag)."""
        await self._set_flags(uids, [b"\\Seen"], action="add")

    async def mark_unread(self, uids: List[int]) -> None:
        """Mark messages as unread (remove \\Seen flag)."""
        await self._set_flags(uids, [b"\\Seen"], action="remove")

    async def flag_messages(self, uids: List[int]) -> None:
        """Add \\Flagged flag (star) to messages."""
        await self._set_flags(uids, [b"\\Flagged"], action="add")

    async def unflag_messages(self, uids: List[int]) -> None:
        """Remove \\Flagged flag from messages."""
        await self._set_flags(uids, [b"\\Flagged"], action="remove")

    async def delete_messages(self, uids: List[int], expunge: bool = True) -> None:
        """Delete messages by adding \\Deleted flag and optionally expunging."""
        if not self.client:
            raise RepairableException("IMAP client not connected.")
        loop = asyncio.get_event_loop()

        def _sync_delete():
            self.client.set_flags(uids, [b"\\Deleted"])  # type: ignore
            if expunge:
                self.client.expunge()  # type: ignore

        await loop.run_in_executor(None, _sync_delete)
        PrintStyle.standard(f"Deleted {len(uids)} message(s)")

    async def move_messages(self, uids: List[int], destination_folder: str) -> None:
        """Move messages to another folder."""
        if not self.client:
            raise RepairableException("IMAP client not connected.")
        loop = asyncio.get_event_loop()

        def _sync_move():
            self.client.move(uids, destination_folder)  # type: ignore

        await loop.run_in_executor(None, _sync_move)
        PrintStyle.standard(f"Moved {len(uids)} message(s) to {destination_folder}")

    async def copy_messages(self, uids: List[int], destination_folder: str) -> None:
        """Copy messages to another folder."""
        if not self.client:
            raise RepairableException("IMAP client not connected.")
        loop = asyncio.get_event_loop()

        def _sync_copy():
            self.client.copy(uids, destination_folder)  # type: ignore

        await loop.run_in_executor(None, _sync_copy)
        PrintStyle.standard(f"Copied {len(uids)} message(s) to {destination_folder}")

    async def _set_flags(
        self, uids: List[int], flags: List[bytes],
        action: Literal["add", "remove", "set"] = "add",
    ) -> None:
        if not self.client:
            raise RepairableException("IMAP client not connected.")
        loop = asyncio.get_event_loop()

        def _sync_flags():
            if action == "add":
                self.client.add_flags(uids, flags)  # type: ignore
            elif action == "remove":
                self.client.remove_flags(uids, flags)  # type: ignore
            else:
                self.client.set_flags(uids, flags)  # type: ignore

        await loop.run_in_executor(None, _sync_flags)

    async def read_messages(
        self,
        download_folder: str,
        filter: Optional[Dict[str, Any]] = None,
        folder: str = "INBOX",
        limit: int = 0,
    ) -> List[Message]:
        """
        Read messages based on filter criteria.

        Args:
            download_folder: Folder to save attachments (relative to /a0/)
            filter: Filter criteria dict with keys:
                - unread: Boolean to filter unread messages (default: True)
                - sender: Sender pattern with wildcards (e.g., "*@company.com")
                - subject: Subject pattern with wildcards (e.g., "*invoice*")
                - since_date: Optional datetime for date filtering
                - before_date: Optional datetime — messages before this date
                - has_attachments: Boolean — only messages with attachments
                - cc: CC pattern with wildcards
                - body: Body content pattern with wildcards
                - flagged: Boolean — only starred/flagged messages
                - to: To pattern with wildcards
            folder: IMAP folder to read from (default: "INBOX")
            limit: Max messages to return (0 = unlimited)

        Returns:
            List of Message objects with attachments saved to download_folder
        """
        filter = filter or {}

        if self.account_type == "imap":
            return await self._fetch_imap_messages(download_folder, filter, folder, limit)
        elif self.account_type == "exchange":
            return await self._fetch_exchange_messages(download_folder, filter, limit=limit)
        else:
            raise RepairableException(f"Unsupported account type: {self.account_type}")

    async def _fetch_imap_messages(
        self,
        download_folder: str,
        filter: Dict[str, Any],
        folder: str = "INBOX",
        limit: int = 0,
    ) -> List[Message]:
        """Fetch messages from IMAP server with advanced filtering."""
        if not self.client:
            raise RepairableException("IMAP client not connected. Call connect() first.")

        loop = asyncio.get_event_loop()
        messages: List[Message] = []

        def _sync_fetch():
            # Select folder (supports any IMAP folder)
            self.client.select_folder(folder)  # type: ignore

            # Build IMAP search criteria
            search_criteria: list = []
            if filter.get("unread", True):
                search_criteria.append("UNSEEN")
            if filter.get("flagged"):
                search_criteria.append("FLAGGED")
            if filter.get("since_date"):
                search_criteria.append("SINCE")
                search_criteria.append(filter["since_date"])
            if filter.get("before_date"):
                search_criteria.append("BEFORE")
                search_criteria.append(filter["before_date"])
            if filter.get("to"):
                search_criteria.append("TO")
                search_criteria.append(filter["to"].replace("*", ""))

            # Search for messages
            if not search_criteria:
                search_criteria = ["ALL"]

            message_ids = self.client.search(search_criteria)  # type: ignore
            return message_ids

        async def _do_fetch():
            return await loop.run_in_executor(None, _sync_fetch)

        message_ids = await _retry_with_backoff(
            _do_fetch,
            max_retries=self.max_retries,
            base_delay=self.retry_delay,
            label="IMAP search",
        )

        if not message_ids:
            PrintStyle.hint("No messages found matching criteria")
            return messages

        PrintStyle.standard(f"Found {len(message_ids)} messages in {folder}")

        # Apply limit (most recent first)
        if limit > 0 and len(message_ids) > limit:
            message_ids = message_ids[-limit:]

        # Fetch and process messages
        for msg_id in message_ids:
            try:
                msg = await self._fetch_and_parse_imap_message(msg_id, download_folder, filter, folder)
                if msg:
                    # Post-fetch client-side filters for criteria IMAP can't handle natively
                    if filter.get("has_attachments") and not msg.has_attachments:
                        continue
                    if filter.get("body") and not fnmatch(msg.body.lower(), filter["body"].lower()):
                        continue
                    if filter.get("cc") and not fnmatch(msg.cc.lower(), filter["cc"].lower()):
                        continue
                    messages.append(msg)
            except Exception as e:
                PrintStyle.error(f"Error processing message {msg_id}: {format_error(e)}")
                continue

        return messages

    async def _fetch_and_parse_imap_message(
        self,
        msg_id: int,
        download_folder: str,
        filter: Dict[str, Any],
        folder: str = "INBOX",
    ) -> Optional[Message]:
        """Fetch and parse a single IMAP message with retry logic for large messages."""
        loop = asyncio.get_event_loop()

        def _sync_fetch():
            try:
                # Try standard RFC822 fetch first — also grab FLAGS for metadata
                return self.client.fetch([msg_id], ["RFC822", "FLAGS"])[msg_id]  # type: ignore
            except Exception as e:
                error_msg = str(e).lower()
                # If "line too long" error, try fetching in parts
                if "line too long" in error_msg or "fetch_failed" in error_msg:
                    PrintStyle.warning(f"Message {msg_id} too large for standard fetch, trying alternative method")
                    try:
                        envelope = self.client.fetch([msg_id], ["BODY.PEEK[]", "FLAGS"])[msg_id]  # type: ignore
                        return envelope
                    except Exception as e2:
                        PrintStyle.error(f"Alternative fetch also failed for message {msg_id}: {format_error(e2)}")
                        raise
                raise

        try:
            async def _do_fetch():
                return await loop.run_in_executor(None, _sync_fetch)

            raw_msg = await _retry_with_backoff(
                _do_fetch, max_retries=1, base_delay=self.retry_delay, label=f"IMAP fetch msg {msg_id}",
            )

            # Extract email data from response
            if b"RFC822" in raw_msg:
                email_data = raw_msg[b"RFC822"]
            elif b"BODY[]" in raw_msg:
                email_data = raw_msg[b"BODY[]"]
            else:
                PrintStyle.error(f"Unexpected response format for message {msg_id}")
                return None

            # Extract flags
            raw_flags = raw_msg.get(b"FLAGS", ())
            flags_list = [f.decode() if isinstance(f, bytes) else str(f) for f in raw_flags]

            email_msg = email.message_from_bytes(email_data)

            # Apply sender filter
            sender = self._decode_header(email_msg.get("From", ""))
            if filter.get("sender") and not fnmatch(sender.lower(), filter["sender"].lower()):
                return None

            # Apply subject filter
            subject = self._decode_header(email_msg.get("Subject", ""))
            if filter.get("subject") and not fnmatch(subject.lower(), filter["subject"].lower()):
                return None

            # Parse message
            msg = await self._parse_message(email_msg, download_folder)

            # Populate elite-level metadata
            msg.uid = msg_id
            msg.folder = folder
            msg.flags = flags_list
            msg.message_id = email_msg.get("Message-ID", "")
            msg.date = email_msg.get("Date", "")
            msg.to = self._decode_header(email_msg.get("To", ""))
            msg.cc = self._decode_header(email_msg.get("Cc", ""))
            msg.bcc = self._decode_header(email_msg.get("Bcc", ""))
            msg.reply_to = self._decode_header(email_msg.get("Reply-To", ""))
            msg.in_reply_to = email_msg.get("In-Reply-To", "")
            msg.references = email_msg.get("References", "")
            msg.has_attachments = len(msg.attachments) > 0
            msg.content_type = email_msg.get_content_type()

            return msg

        except Exception as e:
            PrintStyle.error(f"Failed to fetch/parse message {msg_id}: {format_error(e)}")
            return None

    async def _fetch_exchange_messages(
        self,
        download_folder: str,
        filter: Dict[str, Any],
        limit: int = 0,
    ) -> List[Message]:
        """Fetch messages from Exchange server with advanced filtering."""
        if not self.exchange_account:
            raise RepairableException("Exchange account not connected. Call connect() first.")

        from exchangelib import Q

        loop = asyncio.get_event_loop()
        messages: List[Message] = []

        def _sync_fetch():
            # Build query
            query = None
            if filter.get("unread", True):
                query = Q(is_read=False)

            if filter.get("sender"):
                sender_pattern = filter["sender"].replace("*", "")
                sender_q = Q(sender__contains=sender_pattern)
                query = query & sender_q if query else sender_q

            if filter.get("subject"):
                subject_pattern = filter["subject"].replace("*", "")
                subject_q = Q(subject__contains=subject_pattern)
                query = query & subject_q if query else subject_q

            if filter.get("has_attachments"):
                att_q = Q(has_attachments=True)
                query = query & att_q if query else att_q

            if filter.get("since_date"):
                date_q = Q(datetime_received__gte=filter["since_date"])
                query = query & date_q if query else date_q

            if filter.get("before_date"):
                date_q = Q(datetime_received__lte=filter["before_date"])
                query = query & date_q if query else date_q

            # Fetch messages from inbox
            inbox = self.exchange_account.inbox
            items = inbox.filter(query) if query else inbox.all()
            items = items.order_by("-datetime_received")
            if limit > 0:
                items = items[:limit]
            return list(items)

        exchange_messages = await loop.run_in_executor(None, _sync_fetch)

        PrintStyle.standard(f"Found {len(exchange_messages)} Exchange messages")

        # Process messages
        for ex_msg in exchange_messages:
            try:
                msg = await self._parse_exchange_message(ex_msg, download_folder)
                if msg:
                    messages.append(msg)
            except Exception as e:
                PrintStyle.error(f"Error processing Exchange message: {format_error(e)}")
                continue

        return messages

    async def _parse_exchange_message(
        self,
        ex_msg,
        download_folder: str,
    ) -> Message:
        """Parse an Exchange message."""
        loop = asyncio.get_event_loop()

        def _get_body():
            return str(ex_msg.text_body or ex_msg.body or "")

        body = await loop.run_in_executor(None, _get_body)

        # Process HTML if present
        if ex_msg.body and str(ex_msg.body).strip().startswith("<"):
            body = self._html_to_text(str(ex_msg.body))

        # Save attachments
        attachment_paths = []
        if ex_msg.attachments:
            for attachment in ex_msg.attachments:
                if hasattr(attachment, "content"):
                    path = await self._save_attachment_bytes(
                        attachment.name,
                        attachment.content,
                        download_folder
                    )
                    attachment_paths.append(path)

        return Message(
            sender=str(ex_msg.sender.email_address) if ex_msg.sender else "",
            subject=str(ex_msg.subject or ""),
            body=body,
            attachments=attachment_paths
        )

    async def _parse_message(
        self,
        email_msg: EmailMessage,
        download_folder: str,
    ) -> Message:
        """
        Parse email message and extract content with inline attachments.

        Processes multipart messages, converts HTML to text, and maintains
        positional context for inline attachments.
        """
        sender = self._decode_header(email_msg.get("From", ""))
        subject = self._decode_header(email_msg.get("Subject", ""))

        # Extract body and attachments
        body = ""
        attachment_paths: List[str] = []
        cid_map: Dict[str, str] = {}  # Map Content-ID to file paths
        body_parts: List[str] = []  # Track parts in order

        if email_msg.is_multipart():
            # Process parts in order to maintain attachment positions
            for part in email_msg.walk():
                content_type = part.get_content_type()
                content_disposition = str(part.get("Content-Disposition", ""))

                # Skip multipart containers
                if part.get_content_maintype() == "multipart":
                    continue

                # Handle attachments
                if "attachment" in content_disposition or part.get("Content-ID"):
                    filename = part.get_filename()
                    if filename:
                        filename = self._decode_header(filename)
                        content = part.get_payload(decode=True)
                        if content:
                            path = await self._save_attachment_bytes(
                                filename, content, download_folder
                            )
                            attachment_paths.append(path)

                            # Map Content-ID for inline images
                            cid = part.get("Content-ID")
                            if cid:
                                cid = cid.strip("<>")
                                cid_map[cid] = path

                            # Add positional marker for non-cid attachments
                            # (cid attachments are positioned via HTML references)
                            if not cid and body_parts:
                                body_parts.append(f"\n[file://{path}]\n")

                # Handle body text
                elif content_type == "text/plain":
                    if not body:  # Use first text/plain as primary body
                        charset = part.get_content_charset() or "utf-8"
                        body = part.get_payload(decode=True).decode(charset, errors="ignore")
                        body_parts.append(body)

                elif content_type == "text/html":
                    if not body:  # Use first text/html as primary body if no text/plain
                        charset = part.get_content_charset() or "utf-8"
                        html_content = part.get_payload(decode=True).decode(charset, errors="ignore")
                        body = self._html_to_text(html_content, cid_map)
                        body_parts.append(body)

            # Combine body parts if we built them up
            if len(body_parts) > 1:
                body = "".join(body_parts)
        else:
            # Single part message
            content_type = email_msg.get_content_type()
            charset = email_msg.get_content_charset() or "utf-8"
            content = email_msg.get_payload(decode=True)
            if content:
                if content_type == "text/html":
                    body = self._html_to_text(content.decode(charset, errors="ignore"), cid_map)
                else:
                    body = content.decode(charset, errors="ignore")

        return Message(
            sender=sender,
            subject=subject,
            body=body,
            attachments=attachment_paths
        )

    def _html_to_text(self, html_content: str, cid_map: Optional[Dict[str, str]] = None) -> str:
        """
        Convert HTML to plain text with inline attachment references.

        Replaces inline images with [file:///a0/...] markers to maintain
        positional context.
        """
        cid_map = cid_map or {}

        # Replace cid: references with file paths before conversion
        if cid_map:
            soup = BeautifulSoup(html_content, "html.parser")
            for img in soup.find_all("img"):
                src = img.get("src", "")
                if src.startswith("cid:"):
                    cid = src[4:]  # Remove "cid:" prefix
                    if cid in cid_map:
                        # Replace with file path marker
                        file_marker = f"[file://{cid_map[cid]}]"
                        img.replace_with(soup.new_string(file_marker))
            html_content = str(soup)

        # Convert HTML to text
        h = html2text.HTML2Text()
        h.ignore_links = False
        h.ignore_images = False
        h.ignore_emphasis = False
        h.body_width = 0  # Don't wrap lines

        text = h.handle(html_content)

        # Clean up extra whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)  # Max 2 consecutive newlines
        text = text.strip()

        return text

    async def _save_attachment_bytes(
        self,
        filename: str,
        content: bytes,
        download_folder: str,
    ) -> str:
        """
        Save attachment to disk and return absolute path.

        Uses Agent Zero's file helpers for path management.
        """
        # Sanitize filename
        filename = files.safe_file_name(filename)

        # Generate unique filename if needed
        unique_id = uuid.uuid4().hex[:8]
        name, ext = os.path.splitext(filename)
        unique_filename = f"{name}_{unique_id}{ext}"

        # Build relative path and save
        relative_path = os.path.join(download_folder, unique_filename)
        files.write_file_bin(relative_path, content)

        # Return absolute path
        abs_path = files.get_abs_path(relative_path)
        return abs_path

    def _decode_header(self, header: str) -> str:
        """Decode email header handling various encodings."""
        if not header:
            return ""

        decoded_parts = []
        for part, encoding in decode_header(header):
            if isinstance(part, bytes):
                decoded_parts.append(part.decode(encoding or "utf-8", errors="ignore"))
            else:
                decoded_parts.append(str(part))

        return " ".join(decoded_parts)


async def read_messages(
    account_type: str = "imap",
    server: str = "",
    port: int = 993,
    username: str = "",
    password: str = "",
    download_folder: str = "usr/email",
    options: Optional[Dict[str, Any]] = None,
    filter: Optional[Dict[str, Any]] = None,
    folder: str = "INBOX",
    limit: int = 0,
) -> List[Message]:
    """
    Convenience wrapper for reading email messages.

    Automatically handles connection and disconnection.

    Args:
        account_type: "imap" or "exchange"
        server: Mail server address
        port: Server port (default 993 for IMAP SSL)
        username: Email username
        password: Email password
        download_folder: Folder to save attachments (relative to /a0/)
        options: Optional configuration dict (ssl, timeout, max_retries, retry_delay)
        filter: Filter criteria dict with keys:
            - unread: Boolean to filter unread messages (default: True)
            - sender: Sender pattern with wildcards
            - subject: Subject pattern with wildcards
            - since_date: Messages since this datetime
            - before_date: Messages before this datetime
            - has_attachments: Only messages with attachments
            - cc: CC pattern with wildcards
            - body: Body content pattern with wildcards
            - flagged: Only starred/flagged messages
            - to: To pattern with wildcards
        folder: IMAP folder to read from (default: "INBOX")
        limit: Max messages to return (0 = unlimited)

    Returns:
        List of Message objects

    Example:
        from python.helpers.email_client import read_messages
        messages = await read_messages(
            server="imap.gmail.com",
            port=993,
            username=secrets.get("EMAIL_USER"),
            password=secrets.get("EMAIL_PASSWORD"),
            download_folder="tmp/email/inbox",
            filter={"unread": True, "sender": "*@company.com"},
            folder="INBOX",
            limit=50,
        )
    """
    client = EmailClient(
        account_type=account_type,
        server=server,
        port=port,
        username=username,
        password=password,
        options=options,
    )

    try:
        await client.connect()
        messages = await client.read_messages(download_folder, filter, folder, limit)
        return messages
    finally:
        await client.disconnect()


async def send_message(
    server: str = "",
    port: int = 587,
    username: str = "",
    password: str = "",
    to: str | List[str] = "",
    subject: str = "",
    body: str = "",
    cc: str | List[str] | None = None,
    bcc: str | List[str] | None = None,
    html_body: str = "",
    attachment_paths: List[str] | None = None,
    use_tls: bool = True,
    options: Optional[Dict[str, Any]] = None,
) -> SendResult:
    """
    Convenience wrapper for sending an email via SMTP.

    Automatically handles connection and disconnection.

    Args:
        server: SMTP server address (e.g., "smtp.gmail.com")
        port: SMTP port (587 for STARTTLS, 465 for SSL)
        username: SMTP username
        password: SMTP password
        to: Recipient address(es)
        subject: Email subject
        body: Plain-text body
        cc: CC address(es)
        bcc: BCC address(es)
        html_body: Optional HTML body
        attachment_paths: List of file paths to attach
        use_tls: Use STARTTLS (True) or direct SSL (False, for port 465)
        options: Optional configuration dict (timeout, max_retries, retry_delay)

    Returns:
        SendResult with success status and message_id

    Example:
        from python.helpers.email_client import send_message
        result = await send_message(
            server="smtp.gmail.com",
            port=587,
            username=secrets.get("EMAIL_USER"),
            password=secrets.get("EMAIL_PASSWORD"),
            to="recipient@example.com",
            subject="Hello from Agent Zero",
            body="This is a test email.",
            attachment_paths=["/path/to/file.pdf"],
        )
    """
    client = EmailClient(
        smtp_server=server,
        smtp_port=port,
        smtp_username=username,
        smtp_password=password,
        smtp_use_tls=use_tls,
        options=options,
    )

    try:
        await client.connect_smtp()
        return await client.send_message(
            to=to,
            subject=subject,
            body=body,
            cc=cc,
            bcc=bcc,
            html_body=html_body,
            attachment_paths=attachment_paths,
        )
    finally:
        await client.disconnect()
