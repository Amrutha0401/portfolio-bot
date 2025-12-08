from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

class CommandRequest(BaseModel):
    """Request model for agent commands"""
    command: str = Field(
        ...,
        description="Natural language command for the agent",
        examples=[
            "Add a dark mode toggle to the navbar",
            "List all files in src/app",
            "Replace the resume.pdf with the file I uploaded",
            "Update the profile picture with the new image"
        ]
    )
    # File upload support - accepts file from frontend
    # Structure: { "name": "resume.pdf", "content": "base64_string", "type": "application/pdf" }
    file_data: Optional[Dict[str, Any]] = Field(
        default=None,
        description="File data when uploading files (name, content as base64, type)"
    )

class CommandResponse(BaseModel):
    """Response model for agent commands"""
    status: str = Field(
        ...,
        description="Status of the command execution",
        examples=["success", "error"]
    )
    response: str = Field(
        ...,
        description="Agent's response with results or error details"
    )

class TestingRequest(BaseModel):
    """Request model for testing agent"""
    branch_name: str = Field(
        ...,
        description="Name of the branch to test",
        examples=["feature/add-contact-form", "fix/navbar-mobile"]
    )
    preview_url: str = Field(
        ...,
        description="Vercel preview URL for the branch",
        examples=["https://amrutha-p-portfolio-feature-contact.vercel.app"]
    )
    changes_description: str = Field(
        ...,
        description="Description of what changes were made",
        examples=[
            "Added contact form component with validation",
            "Fixed mobile menu closing issue",
            "Updated hero section styling"
        ]
    )

class TestingResponse(BaseModel):
    """Response model for testing agent"""
    status: str = Field(
        ...,
        description="Status of the testing execution",
        examples=["success", "error"]
    )
    test_passed: bool = Field(
        ...,
        description="Whether the tests passed or failed"
    )
    report: str = Field(
        ...,
        description="Detailed testing report with analysis"
    )
    branch_name: str = Field(
        ...,
        description="Branch that was tested"
    )
    preview_url: str = Field(
        ...,
        description="Preview URL that was analyzed"
    )

class WorkflowRequest(BaseModel):
    """Request model for full workflow"""
    command: str = Field(
        ...,
        description="Command to execute in the automated workflow"
    )
    auto_merge: Optional[bool] = Field(
        default=False,
        description="Whether to automatically create PR if tests pass"
    )

class WorkflowResponse(BaseModel):
    """Response model for full workflow"""
    status: str
    coding_result: str
    testing_result: Optional[str] = None
    test_passed: Optional[bool] = None
    branch_name: Optional[str] = None
    preview_url: Optional[str] = None
    pr_created: Optional[bool] = None
    pr_url: Optional[str] = None
